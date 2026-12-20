use crate::{mpsc, stream::Stream};
use std::{
    pin::Pin,
    task::{Context, Poll},
};

pub struct Sender<T> {
    letters: mpsc::UnboundedSender<T>,
}

impl<T> Clone for Sender<T> {
    fn clone(&self) -> Self {
        Self {
            letters: self.letters.clone(),
        }
    }
}

pub struct Receiver<T> {
    letters: mpsc::UnboundedReceiver<T>,
}

#[must_use]
pub fn channel<T>() -> (Sender<T>, Receiver<T>) {
    let (letters, received) = mpsc::unbounded_channel();
    (Sender { letters }, Receiver { letters: received })
}

impl<T> Sender<T> {
    pub fn send(&self, message: T) -> Result<(), T> {
        self.letters.send(message).map_err(|error| error.0)
    }

    pub fn close(&self) {
        self.letters.close();
    }

    #[must_use]
    pub fn is_closed(&self) -> bool {
        self.letters.is_closed()
    }
}

impl<T> Stream for Receiver<T> {
    type Item = T;

    fn poll_next(mut self: Pin<&mut Self>, context: &mut Context<'_>) -> Poll<Option<T>> {
        self.letters.poll_recv(context)
    }
}
