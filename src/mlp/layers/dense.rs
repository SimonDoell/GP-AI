use crate::tensor::*;
use crate::parameter::*;
use crate::layer::*;
use crate::optimizer::*;

pub struct Dense {
    weights: Parameter,
    biases: Parameter,
    cached_activation: Tensor<f32>
}

impl Dense {
    pub fn new(fan_in: usize, fan_out: usize, optimizer: impl OptimiterConstructor) -> Box<dyn Layer> {
        let shape = [fan_out, fan_in, 1];
        
        Box::new(Self {
            weights: Parameter::new(shape, optimizer.create(shape)),
            biases:  Parameter::new(shape, optimizer.create(shape)),
            cached_activation: Tensor::new(shape)
        })
    }
}

impl Layer for Dense {
    fn forward(&mut self, input: &Tensor<f32>, output: &mut Tensor<f32>, train: bool) {
        
    }

    fn backward(&mut self, input: &Tensor<f32>, output: &mut Tensor<f32>) {
        
    }
}