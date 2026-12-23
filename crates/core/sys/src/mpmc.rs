use std::{
    array,
    cell::UnsafeCell,
    iter,
    mem::MaybeUninit,
    ptr,
    sync::atomic::{AtomicPtr, AtomicU8, AtomicUsize, Ordering},
};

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
    next: AtomicPtr<Self>,
    cells: [Cell<T>; BLOCK],
}

impl<T> Block<T> {
    fn boxed() -> *mut Self {
        Box::into_raw(Box::new(Self {
            pushed: AtomicUsize::new(0),
            popped: AtomicUsize::new(0),
            next: AtomicPtr::new(ptr::null_mut()),
            cells: array::from_fn(|_| Cell::new()),
        }))
    }

    fn drained(&self) -> bool {
        let popped = self.popped.load(Ordering::SeqCst);
        popped >= self.pushed.load(Ordering::SeqCst).min(BLOCK)
    }

    fn linked(&self) -> *mut Self {
        let next = self.next.load(Ordering::SeqCst);
        if !next.is_null() {
            return next;
        }
        let block = Self::boxed();
        match self
            .next
            .compare_exchange(next, block, Ordering::SeqCst, Ordering::SeqCst)
        {
            Ok(_) => block,
            Err(linked) => {
                drop(unsafe { Box::from_raw(block) });
                linked
            }
        }
    }
}

impl<T> Drop for Block<T> {
    fn drop(&mut self) {
        for cell in &self.cells {
            drop(cell.take());
        }
    }
}

unsafe fn free<T>(from: *mut Block<T>, until: *mut Block<T>) {
    let mut block = from;
    while block != until {
        let freed = unsafe { Box::from_raw(block) };
        block = freed.next.load(Ordering::Acquire);
    }
}

struct Passed<T> {
    oldest: *mut Block<T>,
    marks: [*mut Block<T>; 2],
}

struct Pin<'a> {
    epoch: usize,
    active: &'a AtomicUsize,
}

impl Drop for Pin<'_> {
    fn drop(&mut self) {
        self.active.fetch_sub(1, Ordering::SeqCst);
    }
}

// Blocks are freed by epochs that count this queue's own operations, so no operation waits for another and none scans
// the process's threads.
//
// An operation pins the epoch it reads and touches blocks only while pinned. The epoch moves from E - 1 to E only when
// nobody is pinned at E - 2, so while an operation is pinned at P the epoch is at most P + 1. The operation that moves
// it to E is pinned at E - 1 until it returns, which keeps the epoch at E and makes it the only user of `passed`. It
// notes the head: blocks before that mark have left the queue, because the head moves on only once the tail has, so
// only operations pinned at E or before can hold one. The move to E + 2 finds none of those pinned and frees them.
pub struct Queue<T> {
    head: AtomicPtr<Block<T>>,
    tail: AtomicPtr<Block<T>>,
    len: AtomicUsize,
    epoch: AtomicUsize,
    active: [AtomicUsize; 2],
    passed: UnsafeCell<Passed<T>>,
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
        let block = Block::boxed();
        Self {
            head: AtomicPtr::new(block),
            tail: AtomicPtr::new(block),
            len: AtomicUsize::new(0),
            epoch: AtomicUsize::new(0),
            active: [const { AtomicUsize::new(0) }; 2],
            passed: UnsafeCell::new(Passed {
                oldest: block,
                marks: [block; 2],
            }),
        }
    }

    fn pin(&self) -> Pin<'_> {
        loop {
            let epoch = self.epoch.load(Ordering::SeqCst);
            let active = &self.active[epoch % 2];
            active.fetch_add(1, Ordering::SeqCst);
            let pin = Pin { epoch, active };
            if self.epoch.load(Ordering::SeqCst) == epoch {
                return pin;
            }
        }
    }

    fn advance(end: &AtomicPtr<Block<T>>, from: *mut Block<T>, to: *mut Block<T>) -> bool {
        end.compare_exchange(from, to, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    fn reclaim(&self, pin: &Pin<'_>) {
        if self.active[(pin.epoch ^ 1) % 2].load(Ordering::SeqCst) != 0
            || self
                .epoch
                .compare_exchange(
                    pin.epoch,
                    pin.epoch.wrapping_add(1),
                    Ordering::SeqCst,
                    Ordering::SeqCst,
                )
                .is_err()
        {
            return;
        }
        let passed = unsafe { &mut *self.passed.get() };
        let [until, mark] = passed.marks;
        passed.marks = [mark, self.head.load(Ordering::SeqCst)];
        let from = std::mem::replace(&mut passed.oldest, until);
        unsafe { free(from, until) };
    }

    pub fn push(&self, mut value: T) {
        self.len.fetch_add(1, Ordering::SeqCst);
        let _pin = self.pin();
        loop {
            let tail = self.tail.load(Ordering::SeqCst);
            let block = unsafe { &*tail };
            let index = block.pushed.fetch_add(1, Ordering::SeqCst);
            if let Some(cell) = block.cells.get(index) {
                match cell.fill(value) {
                    Ok(()) => return,
                    Err(refused) => value = refused,
                }
            } else {
                Self::advance(&self.tail, tail, block.linked());
            }
        }
    }

    pub fn pop(&self) -> Option<T> {
        if self.len.load(Ordering::SeqCst) == 0 {
            return None;
        }
        let pin = self.pin();
        loop {
            let head = self.head.load(Ordering::SeqCst);
            let block = unsafe { &*head };
            if !block.drained() {
                let index = block.popped.fetch_add(1, Ordering::SeqCst);
                if let Some(value) = block.cells.get(index).and_then(Cell::take) {
                    self.len.fetch_sub(1, Ordering::SeqCst);
                    return Some(value);
                }
                continue;
            }
            if block.popped.load(Ordering::SeqCst) < BLOCK {
                return None;
            }
            let next = block.next.load(Ordering::SeqCst);
            if next.is_null() {
                return None;
            }
            Self::advance(&self.tail, head, next);
            if Self::advance(&self.head, head, next) {
                self.reclaim(&pin);
            }
        }
    }

    pub fn drain(&self) -> Vec<T> {
        iter::from_fn(|| self.pop()).collect()
    }

    // `len` counts a push before its value is there, so zero proves the queue empty with one load. A caller that retries
    // while the queue holds values must not wait for a push in progress, so any other count asks the blocks.
    pub fn is_empty(&self) -> bool {
        if self.len.load(Ordering::SeqCst) == 0 {
            return true;
        }
        let _pin = self.pin();
        let head = unsafe { &*self.head.load(Ordering::SeqCst) };
        head.drained() && head.next.load(Ordering::SeqCst).is_null()
    }
}

impl<T> Drop for Queue<T> {
    fn drop(&mut self) {
        unsafe { free(self.passed.get_mut().oldest, ptr::null_mut()) };
    }
}
