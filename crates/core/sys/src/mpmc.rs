use std::{
    array,
    cell::UnsafeCell,
    iter,
    mem::{self, MaybeUninit},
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
        for cell in &mut self.cells {
            if *cell.state.get_mut() == FULL {
                unsafe { cell.value.get_mut().assume_init_drop() };
            }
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
    mark: *mut Block<T>,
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
// An operation counts itself in `active` under the parity of the epoch it read, and touches blocks only while counted.
// The operation that moves the epoch from E to E + 1 first notes the head, and then finds nobody counted under the
// parity of E - 1. It stays counted under E's own parity until it returns, which stops the next move, so it alone uses
// `passed`. It frees the blocks before the head that the move to E noted, and leaves its own note for the next move.
//
// Those blocks are out of reach. Since their head was noted, the move to E found one count at zero and this move found
// the other, so every operation counted before the note has ended, under whichever parity. An operation counted after
// it starts from that head or a later one, or from the tail, which the head never passes.
#[repr(align(128))]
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
                mark: block,
            }),
        }
    }

    fn pin(&self) -> Pin<'_> {
        let epoch = self.epoch.load(Ordering::SeqCst);
        let active = &self.active[epoch % 2];
        active.fetch_add(1, Ordering::SeqCst);
        Pin { epoch, active }
    }

    fn advance(end: &AtomicPtr<Block<T>>, from: *mut Block<T>, to: *mut Block<T>) -> bool {
        end.compare_exchange(from, to, Ordering::SeqCst, Ordering::SeqCst)
            .is_ok()
    }

    fn reclaim(&self, pin: &Pin<'_>) {
        let head = self.head.load(Ordering::SeqCst);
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
        let until = mem::replace(&mut passed.mark, head);
        let from = mem::replace(&mut passed.oldest, until);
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
