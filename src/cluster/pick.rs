//! One value rule for starting, continuing, and pre-empting long solves.

use super::learn::RoundLengths;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex, MutexGuard};
use std::time::{Duration, Instant};

const QUEUE: usize = 4;
const POLL: Duration = Duration::from_millis(50);

#[derive(Clone, Copy, Debug)]
pub(super) struct Candidate {
    /// The common screen predictor orders the queue.
    pub score: f64,
    /// Local held-out outcomes estimate success against the finish-time target.
    pub chance: f64,
    pub remaining: f64,
}

impl Candidate {
    pub(super) fn value(self, rounds: &RoundLengths, age: f64) -> f64 {
        self.chance.clamp(0.0, 1.0) * rounds.finish_probability(age, self.remaining)
            / self.remaining.max(0.001)
    }
}

pub(super) fn preempt(
    running: Candidate,
    replacement: Candidate,
    rounds: &RoundLengths,
    age: f64,
) -> bool {
    replacement.value(rounds, age) > running.value(rounds, age)
}

pub(super) struct DeepLine {
    state: Mutex<Line>,
    changed: Condvar,
}

struct Waiting {
    ticket: u64,
    score: f64,
    resumed: bool,
}

struct Line {
    round: Option<Instant>,
    epoch: u64,
    complete_round: bool,
    hit: bool,
    running: Option<Running>,
    next: u64,
    queue: Vec<Waiting>,
}

struct Running {
    candidate: Candidate,
    updated: Instant,
    preempt: Arc<AtomicBool>,
}

impl Running {
    fn remaining(&self) -> Candidate {
        Candidate {
            remaining: (self.candidate.remaining - self.updated.elapsed().as_secs_f64()).max(0.001),
            ..self.candidate
        }
    }
}

impl DeepLine {
    pub(super) fn new() -> Self {
        Self {
            state: Mutex::new(Line {
                round: None,
                epoch: 0,
                complete_round: false,
                hit: false,
                running: None,
                next: 0,
                queue: Vec::new(),
            }),
            changed: Condvar::new(),
        }
    }

    fn lock(&self) -> MutexGuard<'_, Line> {
        self.state.lock().unwrap_or_else(|p| p.into_inner())
    }

    pub(super) fn begin_lease(&self) -> u64 {
        let mut line = self.lock();
        line.round.get_or_insert_with(Instant::now);
        line.epoch
    }

    pub(super) fn age(&self) -> f64 {
        self.lock()
            .round
            .map_or(0.0, |at| at.elapsed().as_secs_f64())
    }

    pub(super) fn mark_hit(&self, epoch: u64) {
        let mut line = self.lock();
        if line.epoch == epoch {
            line.hit = true;
        }
    }

    /// Sibling leases carry the same epoch. Only the first cancellation ends it.
    /// The first observed round may have started before this miner, so omit it.
    pub(super) fn end_round(&self, epoch: u64) -> Option<f64> {
        let mut line = self.lock();
        if line.epoch != epoch {
            return None;
        }
        let elapsed = line.round.map(|at| at.elapsed().as_secs_f64());
        let observed = if line.complete_round && !line.hit {
            elapsed
        } else {
            None
        };
        line.epoch += 1;
        line.complete_round = true;
        line.hit = false;
        line.round = Some(Instant::now());
        self.changed.notify_all();
        observed
    }

    pub(super) fn wait(
        &self,
        candidate: &dyn Fn() -> Candidate,
        rounds: &dyn Fn() -> RoundLengths,
        stopped: &dyn Fn() -> bool,
        tick: &dyn Fn(),
        resumed: bool,
    ) -> Option<DeepTurn<'_>> {
        let initial = candidate();
        let mut line = self.lock();
        let ticket = line.next;
        line.next += 1;
        line.queue.push(Waiting {
            ticket,
            score: initial.score,
            resumed,
        });
        line.queue
            .sort_by(|a, b| b.score.total_cmp(&a.score).then(a.ticket.cmp(&b.ticket)));
        // Paused jobs own work already done. Evict only unstarted candidates.
        let mut fresh = 0;
        line.queue.retain(|item| {
            if item.resumed {
                return true;
            }
            fresh += 1;
            fresh <= QUEUE
        });
        self.changed.notify_all();
        loop {
            // Reporting can lock the round state, so run callbacks outside the queue lock.
            drop(line);
            tick();
            let stop = stopped();
            let bid = candidate();
            let rounds = rounds();
            line = self.lock();
            let place = line.queue.iter().position(|item| item.ticket == ticket)?;
            if stop {
                line.queue.remove(place);
                self.changed.notify_all();
                return None;
            }
            if place == 0 {
                let age = line.round.map_or(0.0, |at| at.elapsed().as_secs_f64());
                match &line.running {
                    Some(running) => {
                        if preempt(running.remaining(), bid, &rounds, age) {
                            running.preempt.store(true, Ordering::Release);
                        }
                    }
                    None => {
                        // An idle GPU starts the best queued salt at once. Pre-emption
                        // swaps in a better arrival, and pause keeps the work done, so
                        // waiting for a better salt only idles the device.
                        {
                            line.queue.remove(place);
                            let preempt = Arc::new(AtomicBool::new(false));
                            line.running = Some(Running {
                                candidate: bid,
                                updated: Instant::now(),
                                preempt: Arc::clone(&preempt),
                            });
                            return Some(DeepTurn {
                                line: self,
                                preempt,
                            });
                        }
                    }
                }
            }
            line = self
                .changed
                .wait_timeout(line, POLL)
                .unwrap_or_else(|p| p.into_inner())
                .0;
        }
    }
}

pub(super) struct DeepTurn<'a> {
    line: &'a DeepLine,
    preempt: Arc<AtomicBool>,
}

impl DeepTurn<'_> {
    pub(super) fn preempted(&self) -> bool {
        self.preempt.load(Ordering::Acquire)
    }

    pub(super) fn progress(&self, chance: f64, remaining: f64) {
        if let Some(running) = &mut self.line.lock().running {
            running.candidate.chance = chance;
            running.candidate.remaining = remaining;
            running.updated = Instant::now();
        }
    }
}

impl Drop for DeepTurn<'_> {
    fn drop(&mut self) {
        self.line.lock().running = None;
        self.line.changed.notify_all();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rounds() -> RoundLengths {
        let mut rounds = RoundLengths::new(100.0, 1.0).unwrap();
        rounds.samples = vec![100.0; 128];
        rounds
    }

    #[test]
    fn a_nearly_finished_solve_keeps_its_remaining_value() {
        let run = Candidate {
            score: 0.4,
            chance: 0.4,
            remaining: 2.0,
        };
        let replacement = Candidate {
            score: 0.9,
            chance: 0.9,
            remaining: 60.0,
        };
        assert!(!preempt(run, replacement, &rounds(), 90.0));
        assert!(preempt(
            Candidate {
                remaining: 60.0,
                ..run
            },
            replacement,
            &rounds(),
            0.0
        ));
    }

    #[test]
    fn sibling_stops_count_one_round_and_a_hit_is_not_a_loss() {
        let line = DeepLine::new();
        let first = line.begin_lease();
        assert_eq!(
            line.end_round(first),
            None,
            "initial round has an unknown start"
        );
        let next = line.begin_lease();
        assert!(line.end_round(next).is_some());
        assert_eq!(line.end_round(next), None);
        let winning = line.begin_lease();
        line.mark_hit(winning);
        assert_eq!(line.end_round(winning), None);
    }

    #[test]
    fn queue_orders_by_the_common_score_and_cancellation_removes_it() {
        let line = DeepLine::new();
        let bid = || Candidate {
            score: 0.5,
            chance: 0.5,
            remaining: 10.0,
        };
        let turn = line
            .wait(&bid, &RoundLengths::default, &|| false, &|| {}, false)
            .unwrap();
        assert!(line
            .wait(&bid, &RoundLengths::default, &|| true, &|| {}, false)
            .is_none());
        assert!(line.lock().queue.is_empty());
        drop(turn);
        assert!(line.lock().running.is_none());
    }

    #[test]
    fn an_idle_device_starts_a_weak_candidate_at_once() {
        let line = DeepLine::new();
        let turn = line.wait(
            &|| Candidate {
                score: 0.01,
                chance: 0.01,
                remaining: 20.0,
            },
            &rounds,
            &|| false,
            &|| {},
            false,
        );
        assert!(turn.is_some());
    }

    #[test]
    fn better_candidate_preempts_and_a_paused_candidate_can_resume() {
        let line = DeepLine::new();
        let weak = || Candidate {
            score: 0.1,
            chance: 0.1,
            remaining: 100.0,
        };
        let strong = || Candidate {
            score: 0.9,
            chance: 0.9,
            remaining: 100.0,
        };
        let turn = line
            .wait(&weak, &RoundLengths::default, &|| false, &|| {}, false)
            .unwrap();
        std::thread::scope(|scope| {
            let other = scope.spawn(|| {
                line.wait(&strong, &RoundLengths::default, &|| false, &|| {}, false)
                    .unwrap()
            });
            while !turn.preempted() {
                std::thread::yield_now();
            }
            drop(turn);
            drop(other.join().unwrap());
        });
        let resumed = line
            .wait(&weak, &RoundLengths::default, &|| false, &|| {}, true)
            .unwrap();
        assert!(!resumed.preempted());
    }

    #[test]
    fn a_full_queue_keeps_the_best_probabilities_and_evicts_the_worst() {
        let line = DeepLine::new();
        let running = || Candidate {
            score: 1.0,
            chance: 1.0,
            remaining: 10.0,
        };
        let turn = line
            .wait(&running, &RoundLengths::default, &|| false, &|| {}, false)
            .unwrap();
        let stop = AtomicBool::new(false);
        std::thread::scope(|scope| {
            for i in 1..=6 {
                let (line, stop) = (&line, &stop);
                scope.spawn(move || {
                    line.wait(
                        &|| Candidate {
                            score: i as f64 / 10.0,
                            chance: 0.01,
                            remaining: 100.0,
                        },
                        &RoundLengths::default,
                        &|| stop.load(Ordering::Relaxed),
                        &|| {},
                        false,
                    )
                });
            }
            while line.lock().next < 7 {
                std::thread::yield_now();
            }
            let scores: Vec<_> = line.lock().queue.iter().map(|q| q.score).collect();
            assert_eq!(scores, [0.6, 0.5, 0.4, 0.3]);
            stop.store(true, Ordering::Relaxed);
            line.changed.notify_all();
        });
        drop(turn);
        assert!(line.lock().queue.is_empty());
    }
}
