use std::sync::atomic::{AtomicIsize, Ordering};

use nanocode_sys::{
    AtomicBox,
    queue::{Consumer, Pop, Queue},
};

struct Held<'a, T> {
    shared: &'a Shared<T>,
    consumer: Option<Box<Consumer>>,
}

impl<'a, T> Held<'a, T> {
    const fn new(shared: &'a Shared<T>, consumer: Box<Consumer>) -> Self {
        Self {
            shared,
            consumer: Some(consumer),
        }
    }

    fn consumer_mut(&mut self) -> &mut Consumer {
        self.consumer
            .as_deref_mut()
            .expect("held consumer is returned only on drop")
    }
}

impl<T> Drop for Held<'_, T> {
    fn drop(&mut self) {
        if let Some(consumer) = self.consumer.take() {
            self.shared.give_back(consumer);
        }
    }
}

pub(crate) struct Shared<T> {
    queue: Queue<T>,
    consumer: AtomicBox<Consumer>,
    len: AtomicIsize,
}

impl<T> Shared<T> {
    pub(crate) fn new() -> Self {
        Self {
            queue: Queue::new(),
            consumer: AtomicBox::empty(),
            len: AtomicIsize::new(0),
        }
    }

    pub(crate) fn push(&self, value: T) {
        self.queue.push(value);
        self.len.fetch_add(1, Ordering::SeqCst);
    }

    pub(crate) fn len(&self) -> usize {
        self.len.load(Ordering::SeqCst).max(0).cast_unsigned()
    }

    pub(crate) fn hold(&self) -> Option<Box<Consumer>> {
        self.consumer
            .take()
            .or_else(|| self.queue.consumer().map(Box::new))
    }

    pub(crate) fn give_back(&self, consumer: Box<Consumer>) {
        self.consumer.store(Some(consumer));
    }

    fn acquire_consumer(&self) -> Option<Held<'_, T>> {
        loop {
            if self.len() == 0 {
                return None;
            }
            if let Some(consumer) = self.hold() {
                return Some(Held::new(self, consumer));
            }
            std::thread::yield_now();
        }
    }

    pub(crate) fn pop_held(&self, consumer: &mut Consumer) -> Option<T> {
        loop {
            match self.queue.pop(consumer) {
                Pop::Value(value) => {
                    self.len.fetch_sub(1, Ordering::SeqCst);
                    return Some(value);
                }
                Pop::Pushing => std::thread::yield_now(),
                Pop::Empty => return None,
            }
        }
    }

    pub(crate) fn pop(&self) -> Option<T> {
        let mut held = self.acquire_consumer()?;
        self.pop_held(held.consumer_mut())
    }

    pub(crate) fn try_pop(&self) -> Option<T> {
        if self.len() == 0 {
            return None;
        }
        let mut held = Held::new(self, self.hold()?);
        self.pop_held(held.consumer_mut())
    }

    pub(crate) fn try_drain(&self) -> Vec<T> {
        let mut drained = Vec::new();
        if let Some(consumer) = self.hold() {
            let mut held = Held::new(self, consumer);
            while let Some(value) = self.pop_held(held.consumer_mut()) {
                drained.push(value);
            }
        }
        drained
    }

    pub(crate) fn drain(&self) -> Vec<T> {
        let mut drained = Vec::new();
        if let Some(mut held) = self.acquire_consumer() {
            while let Some(value) = self.pop_held(held.consumer_mut()) {
                drained.push(value);
            }
        }
        drained
    }
}
