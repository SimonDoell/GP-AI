use crate::tensor::*;

pub trait Optimizer {
    fn step(&mut self, value: &mut Tensor<f32>, gradient: &mut Tensor<f32>, lr: f32);
}

pub trait OptimiterConstructor {
    fn create(&self, shape: [usize; 3]) -> Box<dyn Optimizer>;
}