pub mod tensor;
pub mod parameter;
pub mod layers;
pub mod optimizers;
pub mod learningrate;

pub use crate::tensor::*;
pub use crate::parameter::*;
pub use crate::layers::*;
pub use crate::optimizers::*;
pub use crate::learningrate::*;

struct LayerData {
    layer: Box<dyn Layer>,
    input: Tensor<f32>,
    
    incoming: Vec<usize>,
    outgoing: Vec<usize>,
}

pub struct MLP {
    layers: Vec<LayerData>,
    lr:     LearningRate,
    batch:  usize,
    step:   usize,
    optimizer_step: usize,
}

impl MLP {
    pub fn new(lr: LearningRate) -> Self {
        Self { layers: Vec::new(), lr: lr, batch: 4, step: 1, optimizer_step: 0 }
    }

    pub fn push_layer(&mut self, layer: Box<dyn Layer>) -> usize {
        let n = self.layers.len();
        self.layers.push(LayerData { layer: layer, input: Tensor::new([0, 0, 0]),  incoming: Vec::new(), outgoing: Vec::new() });
        n
    }

    pub fn connect_layer(&mut self, from: usize, to: usize) {
        assert!(from < to);
        assert!(from < self.layers.len());
        assert!(to   < self.layers.len());

        self.layers[from].outgoing.push(to);
        self.layers[to].incoming.push(from);
    }

    pub fn forward(&mut self, inout: &mut Tensor<f32>) {
        todo!();
    }
    
    pub fn train(&mut self, input: &Tensor<f32>, desired_output: &Tensor<f32>) {
        todo!();
    }
}