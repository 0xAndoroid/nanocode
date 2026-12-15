use nanocode_sync::{mpsc, oneshot};
use std::{any::Any, panic::AssertUnwindSafe, sync::Arc, time::Duration};

pub(crate) const STOPPED: &str = "Computer use stopped; whether the action took effect is unknown.";

type Job<S> = Box<dyn FnOnce(&mut S) + Send>;

pub(crate) struct Worker<S> {
    jobs: mpsc::UnboundedSender<Job<S>>,
}

pub(crate) enum Refused {
    Busy,
    Stopped,
}

pub(crate) type Finished<R> = oneshot::Receiver<Result<R, Box<dyn Any + Send>>>;

impl<S: Send + 'static> Worker<S> {
    pub(crate) fn spawn(name: &str, mut state: S) -> std::io::Result<Self> {
        let (jobs, mut received) = mpsc::unbounded_channel::<Job<S>>();
        std::thread::Builder::new()
            .name(name.to_owned())
            .spawn(move || {
                while let Some(job) = received.blocking_recv() {
                    job(&mut state);
                }
            })?;
        Ok(Self { jobs })
    }

    pub(crate) async fn run<R: Send + 'static>(
        self: &Arc<Self>,
        queued: Option<Duration>,
        job: impl FnOnce(&mut S) -> R + Send + 'static,
    ) -> Result<Finished<R>, Refused> {
        let (started, mut start) = oneshot::channel();
        let (finished, finish) = oneshot::channel();
        let kept = Arc::clone(self);
        let job: Job<S> = Box::new(move |state| {
            let _kept = kept;
            if started.send(()).is_err() {
                return;
            }
            let ran = std::panic::catch_unwind(AssertUnwindSafe(|| job(state)));
            drop(finished.send(ran));
        });
        self.jobs.send(job).map_err(|_| Refused::Stopped)?;
        let started = match queued {
            Some(queued) => nanocode_platform::timeout(queued, &mut start).await,
            None => Ok((&mut start).await),
        };
        match started {
            Ok(Ok(())) => Ok(finish),
            Ok(Err(_)) => Err(Refused::Stopped),
            Err(_) => {
                start.close();
                match start.try_recv() {
                    Ok(()) => Ok(finish),
                    Err(_) => Err(Refused::Busy),
                }
            }
        }
    }
}
