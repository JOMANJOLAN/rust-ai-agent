use std::sync::OnceLock;
use tokio::sync::Semaphore;

static SEMAPHORE: OnceLock<Semaphore> = OnceLock::new();
static PERMITS: usize = 10;

pub fn get_semaphore() -> &'static Semaphore {
    SEMAPHORE.get_or_init(|| Semaphore::new(PERMITS))
}
