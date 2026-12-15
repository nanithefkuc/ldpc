use crate::error::Error;
use alloc::boxed::Box;
use alloc::vec::Vec;
use core::mem::size_of;

pub(crate) fn try_reserve_vec<T>(len: usize) -> Result<Vec<T>, Error> {
    let mut vec = Vec::new();
    let bytes = len.saturating_mul(size_of::<T>());
    vec.try_reserve_exact(len)
        .map_err(|_| Error::Allocation { bytes })?;
    Ok(vec)
}

pub(crate) fn alloc_vec_filled<T: Clone>(len: usize, value: T) -> Result<Vec<T>, Error> {
    let mut vec = try_reserve_vec(len)?;
    vec.resize(len, value);
    Ok(vec)
}

pub(crate) fn alloc_boxed_filled<T: Clone>(len: usize, value: T) -> Result<Box<[T]>, Error> {
    Ok(alloc_vec_filled(len, value)?.into_boxed_slice())
}
