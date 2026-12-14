use std::ops::{AddAssign, Deref, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Sub, SubAssign};
use std::cmp::{PartialEq};
use std::iter::{Iterator};

#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<T> {
    values:  Box<[T]>,
    shape:   [usize; 3],
    strides: [usize; 3],
}

impl<T> Index<usize> for Tensor<T> {
    type Output = T;
    fn index(&self, index: usize) -> &Self::Output {
        &self.values[index]
    }
}

impl<T> IndexMut<usize> for Tensor<T> {
    fn index_mut(&mut self, index: usize) -> &mut T {
        &mut self.values[index]
    }
}

impl<T> Index<[usize; 3]> for Tensor<T> {
    type Output = T;
    fn index(&self, index: [usize; 3]) -> &Self::Output {
        self.at(index)
    }
}

impl<T> IndexMut<[usize; 3]> for Tensor<T> {
    fn index_mut(&mut self, index: [usize; 3]) -> &mut Self::Output {
        self.at_mut(index)
    }
}

impl<T> Tensor<T> {
    pub fn new(shape: [usize; 3]) -> Self where T: Clone + Default {
        Self {
            values: vec![T::default(); shape[0] * shape[1] * shape[2]].into(),
            shape: shape,
            strides: [1, shape[0], shape[0] * shape[1]]
        }
    }
    
    fn get_index(&self, index: [usize; 3]) -> usize {
        (index[0] * self.strides[0]) + (index[1] * self.strides[1]) + (index[2] * self.strides[2])
    }

    pub fn get(&self, index: [usize; 3]) -> Option<&T> {
        if index[0] >= self.shape[0] || index[1] >= self.shape[1] || index[2] >= self.shape[2] {
            None
        } else {
            Some(&self.values[self.get_index(index)])
        }
    }

    pub fn get_mut(&mut self, index: [usize; 3]) -> Option<&mut T> {
        if index[0] >= self.shape[0] || index[1] >= self.shape[1] || index[2] >= self.shape[2] {
            None
        } else {
            Some(&mut self.values[self.get_index(index)])
        }
    }
    
    pub fn at(&self, index: [usize; 3]) -> &T {
        assert!(index[0] < self.shape[0]);
        assert!(index[1] < self.shape[1]);
        assert!(index[2] < self.shape[2]);
        &self.values[self.get_index(index)]
    }

    pub fn at_mut(&mut self, index: [usize; 3]) -> &mut T {
        assert!(index[0] < self.shape[0]);
        assert!(index[1] < self.shape[1]);
        assert!(index[2] < self.shape[2]);
        &mut self.values[self.get_index(index)]
    }

    pub fn get_shape(&self) -> [usize; 3] {
        self.shape
    }

    pub fn mulf(&mut self, value: T) where T: MulAssign + Clone {
        for v in &mut self.values {
            (*v) *= value.clone();
        }
    }

    pub fn divf(&mut self, value: T) where T: DivAssign + Clone {
        for v in &mut self.values {
            (*v) /= value.clone();
        }
    }

    pub fn add_into(a: &Tensor<T>, b: &mut Tensor<T>) where T: AddAssign + Clone + Default {
        assert!(a.shape == b.shape);

        for i in 0..a.values.len() {
            b[i] += a[i].clone();
        }
    }

    pub fn sub_into(a: &Tensor<T>, b: &mut Tensor<T>) where T: SubAssign + Clone + Default {
        assert!(a.shape == b.shape);

        for i in 0..a.values.len() {
            b[i] -= a[i].clone();
        }
    }

    pub fn from_fn(mut f: impl FnMut(usize, usize, usize) -> T, shape: [usize; 3]) -> Self where T: Clone + Default {
        let mut result = Tensor::<T>::new(shape);

        for k in 0..shape[2] {
            for j in 0..shape[1] {
                for i in 0..shape[0] {
                    result[[i, j, k]] = f(i, j, k);
                }
            }
        }

        result
    }

    pub fn from_slice(slice: &[T], shape: [usize; 3]) -> Self where T: Clone {
        assert!(slice.len() == shape[0] * shape[1] * shape[2]);
        Self { values: slice.into(), shape: shape, strides: [1, shape[0], shape[0] * shape[1]] }
    }

    pub fn fill(&mut self, value: T) where T: Clone {
        for v in &mut self.values {
            *v = value.clone();
        }
    }

    pub fn zero(&mut self) where T: Clone + Default {
        self.values.fill(T::default());
    }

    pub fn reinitialize(&mut self, shape: [usize; 3]) where T: Clone + Default {
        if (self.shape == shape) {
            self.zero();
        } else {
            *self = Tensor::new(shape);
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn reinit_same_shape() {
        let mut t = Tensor::<f32>::from_fn(|x, y, z| x as f32, [4, 4, 4]);
        t.reinitialize([4, 4, 4]);
        assert_eq!(Tensor::<f32>::new([4, 4, 4]), t);
    }

    #[test]
    fn reinit_diff_shape() {
        let mut t = Tensor::<f32>::from_fn(|x, y, z| x as f32, [4, 4, 4]);
        t.reinitialize([6, 6, 6]);
        assert_eq!(Tensor::<f32>::new([6, 6, 6]), t);
    }
}