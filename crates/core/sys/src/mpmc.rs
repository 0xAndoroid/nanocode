use std::{
    array,
    cell::UnsafeCell,
    iter,
    mem::MaybeUninit,
    ptr,
    sync::{
        Arc,
        atomic::{AtomicU8, AtomicUsize, Ordering},
    },
};

use crate::{Swap, SwapOption};

const BLOCK: usize = 32;

const EMPTY: u8 = 0;
const FULL: u8 = 1;
const TAKEN: u8 = 2;

struct Cell<T> {
    state: AtomicU8,
    value: UnsafeCell<MaybeUninit<T>>,
}

impl<T> Cell<T> {
    const fn new() -> Self {
        Self {
            state: AtomicU8::new(EMPTY),
            value: UnsafeCell::new(MaybeUninit::uninit()),
        }
    }

    fn fill(&self, value: T) -> Result<(), T> {
        unsafe { (*self.value.get()).write(value) };
        match self
            .state
            .compare_exchange(EMPTY, FULL, Ordering::AcqRel, Ordering::Relaxed)
        {
            Ok(_) => Ok(()),
            Err(_) => Err(unsafe { (*self.value.get()).assume_init_read() }),
        }
    }

    fn take(&self) -> Option<T> {
        if self.state.load(Ordering::Acquire) == FULL {
            self.state.store(TAKEN, Ordering::Release);
        } else if self.state.swap(TAKEN, Ordering::AcqRel) != FULL {
            return None;
        }
        Some(unsafe { (*self.value.get()).assume_init_read() })
    }
}

struct Block<T> {
    pushed: AtomicUsize,
    popped: AtomicUsize,
    next: SwapOption<Self>,
    cells: [Cell<T>; BLOCK],
}

impl<T> Block<T> {
    fn new() -> Self {
        Self {
            pushed: AtomicUsize::new(0),
            popped: AtomicUsize::new(0),
            next: SwapOption::empty(),
            cells: array::from_fn(|_| Cell::new()),
        }
    }

    fn drained(&self) -> bool {
        let popped = self.popped.load(Ordering::SeqCst);
        popped >= self.pushed.load(Ordering::SeqCst).min(BLOCK)
    }
}

impl<T> Drop for Block<T> {
    fn drop(&mut self) {
        for cell in &self.cells {
            drop(cell.take());
        }
        let mut next = self.next.swap(None);
        while let Some(block) = next.and_then(Arc::into_inner) {
            next = block.next.swap(None);
        }
    }
}

pub struct Queue<T> {
    head: Swap<Block<T>>,
    tail: Swap<Block<T>>,
}

unsafe impl<T: Send> Send for Queue<T> {}
unsafe impl<T: Send> Sync for Queue<T> {}

impl<T> Default for Queue<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> Queue<T> {
    #[must_use]
    pub fn new() -> Self {
        let block = Arc::new(Block::new());
        Self {
            head: Swap::new(block.clone()),
            tail: Swap::new(block),
        }
    }

    pub fn push(&self, mut value: T) {
        loop {
            let tail = self.tail.load();
            let index = tail.pushed.fetch_add(1, Ordering::SeqCst);
            if let Some(cell) = tail.cells.get(index) {
                match cell.fill(value) {
                    Ok(()) => return,
                    Err(refused) => value = refused,
                }
                continue;
            }
            if tail.next.load().is_none() {
                tail.next
                    .compare_and_swap(ptr::null(), Some(Arc::new(Block::new())));
            }
            if let Some(next) = tail.next.load_full() {
                self.tail.compare_and_swap(&tail, next);
            }
        }
    }

    pub fn pop(&self) -> Option<T> {
        loop {
            let head = self.head.load();
            if !head.drained() {
                let index = head.popped.fetch_add(1, Ordering::SeqCst);
                if let Some(value) = head.cells.get(index).and_then(Cell::take) {
                    return Some(value);
                }
                continue;
            }
            if head.popped.load(Ordering::SeqCst) < BLOCK {
                return None;
            }
            let next = head.next.load_full()?;
            self.head.compare_and_swap(&head, next);
        }
    }

    pub fn drain(&self) -> Vec<T> {
        iter::from_fn(|| self.pop()).collect()
    }

    pub fn is_empty(&self) -> bool {
        let head = self.head.load();
        head.drained() && head.next.load().is_none()
    }
}
