use crate::tensor::*;

pub trait Layer {
    fn forward (&mut self, input: &Tensor<f32>, output: &mut Tensor<f32>, train: bool);
    fn backward(&mut self, input: &Tensor<f32>, output: &mut Tensor<f32>);
}