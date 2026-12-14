use crate::tensor::*;
use crate::optimizer::*;

pub struct Parameter {
    pub value:     Tensor<f32>,
    pub gradient:  Tensor<f32>,
    optimizer: Box<dyn Optimizer>,
}

impl Parameter {
    pub fn new(shape: [usize; 3], optimizer: Box<dyn Optimizer>) -> Self {
        Self { value: Tensor::new(shape), gradient: Tensor::new(shape), optimizer: optimizer }
    }
    
    pub fn step(&mut self, lr: f32) {
        self.optimizer.step(&mut self.value, &mut self.gradient, lr);
    }
}