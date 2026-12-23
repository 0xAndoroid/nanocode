use std::sync::atomic::{AtomicBool, Ordering};

use nanocode_sys::mpmc::Queue;

use crate::rng::Rng;

const PRODUCERS_MAX: u64 = 4;
const CONSUMERS_MAX: u64 = 8;
const VALUES_MAX: u64 = 512;

#[derive(Clone, Copy, Debug)]
pub struct Queues {
    producers: u64,
    consumers: u64,
    values: u64,
}

pub fn queues_of(rng: &mut Rng) -> Queues {
    Queues {
        producers: rng.range(1, PRODUCERS_MAX),
        consumers: rng.range(1, CONSUMERS_MAX),
        values: rng.range(1, VALUES_MAX),
    }
}

impl Queues {
    pub fn describe(self) -> String {
        format!(
            "queues=p{}c{}v{}",
            self.producers, self.consumers, self.values
        )
    }
}

pub fn queues(plan: Queues, loses_pop: bool) -> Result<(), String> {
    let queue = Queue::new();
    let pushed = AtomicBool::new(false);
    let mut popped: Vec<Vec<(u64, u64)>> = std::thread::scope(|scope| {
        let consumers: Vec<_> = (0..plan.consumers)
            .map(|_| {
                scope.spawn(|| {
                    let mut popped = Vec::new();
                    loop {
                        let last = pushed.load(Ordering::SeqCst);
                        match queue.pop() {
                            Some(value) => popped.push(value),
                            None if last => return popped,
                            None => std::thread::yield_now(),
                        }
                    }
                })
            })
            .collect();
        std::thread::scope(|scope| {
            for producer in 0..plan.producers {
                let queue = &queue;
                scope.spawn(move || {
                    for value in 0..plan.values {
                        queue.push((producer, value));
                    }
                });
            }
        });
        pushed.store(true, Ordering::SeqCst);
        consumers
            .into_iter()
            .map(|consumer| consumer.join().expect("a consumer ends"))
            .collect()
    });
    if loses_pop {
        popped.iter_mut().find_map(Vec::pop);
    }
    if !queue.is_empty() {
        return Err("a queue every consumer found empty says it holds a value".to_owned());
    }
    for producer in 0..plan.producers {
        if popped.iter().any(|popped| {
            !popped
                .iter()
                .filter(|(from, _)| *from == producer)
                .is_sorted_by(|(_, earlier), (_, later)| earlier < later)
        }) {
            return Err(format!(
                "a consumer popped producer {producer}'s values out of their push order"
            ));
        }
    }
    let mut values = popped.concat();
    values.sort_unstable();
    let expected = (0..plan.producers)
        .flat_map(|producer| (0..plan.values).map(move |value| (producer, value)));
    if values.iter().copied().eq(expected) {
        Ok(())
    } else {
        Err(format!(
            "{} values pushed and {} popped: a value was lost or popped twice",
            plan.producers * plan.values,
            values.len()
        ))
    }
}
