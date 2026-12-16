use std::{
    any::Any,
    cell::RefCell,
    future::Future,
    mem::ManuallyDrop,
    pin::Pin,
    sync::Arc,
    task::{Context, Poll},
};

use nanocode_sys::AtomicArc;

type Values = Vec<Arc<dyn Any + Send + Sync>>;

#[derive(Clone)]
pub struct TaskContext(Option<Arc<Values>>);

thread_local! {
    // Other thread locals can drop scoped futures during teardown. They still
    // need this slot; Restore owns every installed value, not a TLS destructor.
    static CURRENT: ManuallyDrop<RefCell<Option<Arc<Values>>>> =
        const { ManuallyDrop::new(RefCell::new(None)) };
}

struct Restore(Option<Arc<Values>>);

impl Drop for Restore {
    fn drop(&mut self) {
        CURRENT.with(|current| current.replace(self.0.take()));
    }
}

impl TaskContext {
    #[must_use]
    pub fn current() -> Self {
        Self(CURRENT.with(|current| current.borrow().clone()))
    }

    #[must_use]
    pub fn get<T: Any + Send + Sync>() -> Option<Arc<T>> {
        CURRENT.with(|current| {
            let current = current.borrow();
            let value = current.as_ref()?.iter().find(|value| value.is::<T>())?;
            value.clone().downcast().ok()
        })
    }

    #[must_use]
    pub fn with<T: Any + Send + Sync>(value: Arc<T>) -> Self {
        let mut values = Self::current().0.unwrap_or_default();
        let entries = Arc::make_mut(&mut values);
        entries.retain(|entry| !entry.is::<T>());
        entries.push(value);
        Self(Some(values))
    }

    fn install(&self) -> Restore {
        Restore(CURRENT.with(|current| current.replace(self.0.clone())))
    }

    pub fn enter<R>(&self, work: impl FnOnce() -> R) -> R {
        let _restore = self.install();
        work()
    }

    pub fn run<F: Future>(self, future: F) -> impl Future<Output = F::Output> {
        Scoped::new(self, future)
    }
}

pub(crate) struct Inherited(AtomicArc<Values>);

impl Inherited {
    pub(crate) fn capture() -> Self {
        Self(AtomicArc::new(TaskContext::current().0))
    }

    pub(crate) fn take(&self) -> TaskContext {
        TaskContext(self.0.take())
    }

    pub(crate) fn store(&self, context: TaskContext) {
        self.0.store(context.0);
    }
}

pub(crate) struct Scoped<F> {
    context: TaskContext,
    future: Pin<Box<F>>,
    restore_after_future: Option<Restore>,
}

impl<F> Scoped<F> {
    pub(crate) fn new(context: TaskContext, future: F) -> Self {
        Self {
            context,
            future: Box::pin(future),
            restore_after_future: None,
        }
    }
}

impl<F: Future> Future for Scoped<F> {
    type Output = F::Output;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        this.context.enter(|| this.future.as_mut().poll(cx))
    }
}

impl<F> Drop for Scoped<F> {
    fn drop(&mut self) {
        self.restore_after_future = Some(self.context.install());
    }
}
