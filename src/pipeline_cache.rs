// SPDX-License-Identifier: AGPL-3.0-or-later
// Copyright (C) 2025 QUIP Protocol Contributors

//! On-disk cache of compiled compute pipelines: one `MTLBinaryArchive` per
//! device and crate version, at
//! `<root>/<CARGO_PKG_VERSION>/<device registry id>.metallib`.
//!
//! The root is `QUIP_METAL_CACHE_DIR` when set, else
//! `~/Library/Caches/network.quip.miner-metal`. A failed load, add, or save
//! logs at `warn` and the device continues without that step: the cache only
//! skips the driver's backend compile and never changes a pipeline.

use metal::foreign_types::ForeignType;
use metal::{
    BinaryArchive, BinaryArchiveDescriptor, ComputePipelineDescriptor, ComputePipelineState,
    Device, FunctionRef, MTLPipelineOption,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard, PoisonError, Weak};

/// Overrides the cache root, for tests and timing runs.
const CACHE_DIR_ENV: &str = "QUIP_METAL_CACHE_DIR";

/// The cache root: `QUIP_METAL_CACHE_DIR`, else the user cache directory.
/// `None` when neither the variable nor `HOME` is set.
pub(crate) fn default_root() -> Option<PathBuf> {
    if let Some(dir) = std::env::var_os(CACHE_DIR_ENV) {
        return Some(PathBuf::from(dir));
    }
    let home = std::env::var_os("HOME")?;
    Some(
        PathBuf::from(home)
            .join("Library/Caches")
            .join("network.quip.miner-metal"),
    )
}

/// One destination's archive and whether it holds pipelines the file does
/// not.
struct Archive {
    path: PathBuf,
    archive: BinaryArchive,
    dirty: bool,
}

/// A handle to the archive of one device. Every handle to the same file in
/// this process shares one archive, so a save from any handle writes the
/// additions of all of them. Another process that writes the same file
/// concurrently can still replace them; its next run adds them again.
pub(crate) struct PipelineCache {
    shared: Arc<Mutex<Archive>>,
}

impl std::fmt::Debug for PipelineCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let archive = self.lock();
        f.debug_struct("PipelineCache")
            .field("path", &archive.path)
            .field("dirty", &archive.dirty)
            .finish_non_exhaustive()
    }
}

/// The archives open in this process, by destination. An entry outlives
/// its last handle only as a dead weak reference, so a later open reloads
/// the file.
static OPEN: Mutex<Vec<(PathBuf, Weak<Mutex<Archive>>)>> = Mutex::new(Vec::new());

impl PipelineCache {
    /// The archive of `device` under `root`: the one already open in this
    /// process, else loaded from disk when present, else empty. `None` when
    /// no archive can be created.
    pub(crate) fn open(device: &Device, root: &Path) -> Option<Self> {
        let path = root
            .join(env!("CARGO_PKG_VERSION"))
            .join(format!("{}.metallib", device.registry_id()));
        let mut open = OPEN.lock().unwrap_or_else(PoisonError::into_inner);
        open.retain(|(_, archive)| archive.strong_count() > 0);
        if let Some(shared) = open
            .iter()
            .find(|(open_path, _)| *open_path == path)
            .and_then(|(_, archive)| archive.upgrade())
        {
            return Some(Self { shared });
        }
        let shared = Arc::new(Mutex::new(Archive::load(device, path.clone())?));
        open.push((path, Arc::downgrade(&shared)));
        Some(Self { shared })
    }

    fn lock(&self) -> MutexGuard<'_, Archive> {
        self.shared.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// Whether the archive holds pipelines its file does not.
    #[cfg(test)]
    pub(crate) fn dirty(&self) -> bool {
        self.lock().dirty
    }

    /// The pipeline of `function`, from the archive when it holds one, else
    /// compiled and added to the archive.
    ///
    /// # Errors
    /// The driver's message when it refuses the pipeline.
    pub(crate) fn pipeline(
        &self,
        device: &Device,
        function: &FunctionRef,
    ) -> Result<ComputePipelineState, String> {
        let mut archive = self.lock();
        let descriptor = ComputePipelineDescriptor::new();
        descriptor.set_compute_function(Some(function));
        descriptor.set_binary_archives(&[&archive.archive]);
        if let Some(pipeline) = archived(device, &descriptor) {
            return Ok(pipeline);
        }
        let pipeline = device.new_compute_pipeline_state(&descriptor)?;
        match archive
            .archive
            .add_compute_pipeline_functions_with_descriptor(&descriptor)
        {
            Ok(true) => archive.dirty = true,
            Ok(false) => tracing::warn!("pipeline cache add refused"),
            Err(e) => tracing::warn!(error = %e, "pipeline cache add failed"),
        }
        Ok(pipeline)
    }

    /// Write the archive when it holds pipelines its file does not. The
    /// archive goes to a temporary file renamed over the old one, so a
    /// concurrent reader sees a whole archive. A failed save keeps the
    /// archive dirty for the next save.
    ///
    /// Two processes that save the same file are last-writer-wins: the
    /// later rename drops the other process's additions. That is acceptable
    /// for a cache, because a lost pipeline costs one recompile on the next
    /// run, which adds it again.
    pub(crate) fn save(&self) {
        let mut archive = self.lock();
        if !archive.dirty {
            return;
        }
        if let Err(e) = archive.write() {
            tracing::warn!(path = %archive.path.display(), error = %e, "pipeline cache save failed");
            return;
        }
        archive.dirty = false;
    }
}

impl Archive {
    /// The archive at `path` when it loads, else an empty one.
    fn load(device: &Device, path: PathBuf) -> Option<Self> {
        let loaded = match std::fs::metadata(&path) {
            Ok(meta) if meta.is_file() => file_url(&path).and_then(|url| {
                let descriptor = BinaryArchiveDescriptor::new();
                descriptor.set_url(&url);
                device
                    .new_binary_archive_with_descriptor(&descriptor)
                    .map_err(|e| {
                        tracing::warn!(path = %path.display(), error = %e, "pipeline cache load failed");
                    })
                    .ok()
            }),
            Ok(_) => {
                tracing::warn!(
                    path = %path.display(),
                    "pipeline cache path is not a regular file"
                );
                None
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => {
                tracing::warn!(
                    path = %path.display(),
                    error = %e,
                    "pipeline cache metadata check failed"
                );
                None
            }
        };
        let archive = match loaded {
            Some(archive) => archive,
            None => device
                .new_binary_archive_with_descriptor(&BinaryArchiveDescriptor::new())
                .map_err(|e| tracing::warn!(error = %e, "pipeline cache unavailable"))
                .ok()?,
        };
        Some(Self {
            path,
            archive,
            dirty: false,
        })
    }

    fn write(&self) -> Result<(), String> {
        let dir = self.path.parent().ok_or("no cache directory")?;
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        // Unique per process and save, so concurrent saves never share a file.
        static SAVES: AtomicUsize = AtomicUsize::new(0);
        let save = SAVES.fetch_add(1, Ordering::Relaxed);
        let partial = self
            .path
            .with_extension(format!("metallib.{}.{save}", std::process::id()));
        let url = file_url(&partial).ok_or("cache path is not UTF-8")?;
        let published = match self.archive.serialize_to_url(&url) {
            Ok(true) => std::fs::rename(&partial, &self.path).map_err(|e| e.to_string()),
            Ok(false) => Err("serialize refused".to_owned()),
            Err(e) => Err(e),
        };
        if published.is_err() {
            let _ = std::fs::remove_file(&partial);
        }
        published
    }
}

/// The pipeline of `descriptor` when one of its archives holds it, without
/// compiling. metal-rs 0.33 exposes no call that takes pipeline options
/// without reflection, so this sends the message via `objc`.
#[expect(
    unexpected_cfgs,
    reason = "objc 0.2 msg_send! expands to cfg(cargo-clippy) the compiler no longer recognizes"
)]
fn archived(
    device: &Device,
    descriptor: &ComputePipelineDescriptor,
) -> Option<ComputePipelineState> {
    use objc::runtime::Object;
    use objc::{msg_send, sel, sel_impl};
    let mut error: *mut Object = std::ptr::null_mut();
    let reflection: *mut *mut Object = std::ptr::null_mut();
    let options = MTLPipelineOption::FailOnBinaryArchiveMiss.bits();
    // SAFETY: `newComputePipelineStateWithDescriptor:options:reflection:error:`
    // takes a descriptor, an `NSUInteger` option mask, a nullable reflection
    // out-pointer, and an error out-pointer. It returns a +1 pipeline or nil.
    let raw: *mut metal::MTLComputePipelineState = unsafe {
        msg_send![&**device, newComputePipelineStateWithDescriptor: &**descriptor
                                                                 options: options
                                                              reflection: reflection
                                                                   error: &mut error]
    };
    // SAFETY: a non-nil result is a +1 reference this wrapper now owns.
    (!raw.is_null()).then(|| unsafe { ComputePipelineState::from_ptr(raw) })
}

/// A file URL for `path`, or `None` when the path is not UTF-8.
#[expect(
    unexpected_cfgs,
    reason = "objc 0.2 msg_send! expands to cfg(cargo-clippy) the compiler no longer recognizes"
)]
fn file_url(path: &Path) -> Option<metal::URL> {
    use objc::runtime::Object;
    use objc::{class, msg_send, sel, sel_impl};
    const UTF8_ENCODING: usize = 4;
    let text = path.to_str()?;
    // SAFETY: `alloc` then `initWithBytes:length:encoding:` returns a +1
    // NSString of the UTF-8 bytes, released after the URL takes its copy.
    // `alloc` then `initFileURLWithPath:` returns a +1 NSURL that the wrapper
    // owns.
    unsafe {
        let string: *mut Object = msg_send![class!(NSString), alloc];
        let string: *mut Object = msg_send![string, initWithBytes: text.as_ptr().cast::<std::ffi::c_void>()
                                                           length: text.len()
                                                         encoding: UTF8_ENCODING];
        if string.is_null() {
            return None;
        }
        let url: *mut Object = msg_send![class!(NSURL), alloc];
        let url: *mut Object = msg_send![url, initFileURLWithPath: string];
        let () = msg_send![string, release];
        (!url.is_null()).then(|| metal::URL::from_ptr(url.cast()))
    }
}
