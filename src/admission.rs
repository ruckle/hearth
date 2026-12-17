use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use tokio::sync::{Notify, OwnedSemaphorePermit, Semaphore};

#[derive(Debug)]
pub(crate) enum AdmissionError {
    Timeout,
    Closed,
}

pub(crate) struct AdmissionControl {
    semaphore: Arc<Semaphore>,
    timeout: Duration,
}

impl AdmissionControl {
    pub(crate) fn new(max_in_flight: usize, timeout: Duration) -> Self {
        Self {
            semaphore: Arc::new(Semaphore::new(max_in_flight)),
            timeout,
        }
    }

    pub(crate) async fn acquire(&self) -> Result<OwnedSemaphorePermit, AdmissionError> {
        self.acquire_timeout(self.timeout).await
    }

    pub(crate) async fn acquire_timeout(
        &self,
        timeout: Duration,
    ) -> Result<OwnedSemaphorePermit, AdmissionError> {
        if timeout.is_zero() {
            return Err(AdmissionError::Timeout);
        }
        match tokio::time::timeout(timeout, self.semaphore.clone().acquire_owned()).await {
            Ok(Ok(permit)) => Ok(permit),
            Ok(Err(_)) => Err(AdmissionError::Closed),
            Err(_) => Err(AdmissionError::Timeout),
        }
    }
}

/// Per-key in-flight count. The limit is read on each acquire, so a later
/// `keys limit` change applies to the next request.
pub(crate) struct KeySlots {
    counts: Mutex<HashMap<i64, usize>>,
    notify: Notify,
}

pub(crate) struct KeyPermit {
    key_id: i64,
    slots: Arc<KeySlots>,
}

impl KeySlots {
    pub(crate) fn new() -> Self {
        Self {
            counts: Mutex::new(HashMap::new()),
            notify: Notify::new(),
        }
    }

    pub(crate) async fn acquire(
        self: &Arc<Self>,
        key_id: i64,
        limit: usize,
        timeout: Duration,
    ) -> Result<KeyPermit, AdmissionError> {
        if timeout.is_zero() {
            return Err(AdmissionError::Timeout);
        }
        match tokio::time::timeout(timeout, self.wait(key_id, limit)).await {
            Ok(()) => Ok(KeyPermit {
                key_id,
                slots: Arc::clone(self),
            }),
            Err(_) => Err(AdmissionError::Timeout),
        }
    }

    async fn wait(&self, key_id: i64, limit: usize) {
        loop {
            let notified = self.notify.notified();
            tokio::pin!(notified);
            {
                let mut counts = self.counts.lock().unwrap_or_else(|err| err.into_inner());
                let count = counts.entry(key_id).or_insert(0);
                if *count < limit {
                    *count += 1;
                    return;
                }
            }
            notified.await;
        }
    }

    fn release(&self, key_id: i64) {
        let mut counts = self.counts.lock().unwrap_or_else(|err| err.into_inner());
        if let Some(count) = counts.get_mut(&key_id) {
            *count = count.saturating_sub(1);
            if *count == 0 {
                counts.remove(&key_id);
            }
        }
        drop(counts);
        self.notify.notify_waiters();
    }
}

impl Drop for KeyPermit {
    fn drop(&mut self) {
        self.slots.release(self.key_id);
    }
}
