use crate::tensor::*;
use crate::optimizer::*;

pub struct SGD {}

impl SGD {
    pub fn new() -> Self {
        Self { }
    }
}

impl Optimizer for SGD {
    fn step(&mut self, value: &mut Tensor<f32>, gradient: &mut Tensor<f32>, lr: f32) {
        gradient.mulf(lr);
        Tensor::sub_into(gradient, value);
        gradient.zero();
    }
}

impl OptimiterConstructor for SGD {
    fn create(&self, shape: [usize; 3]) -> Box<dyn Optimizer> {
        Box::new(SGD{})
    }
}