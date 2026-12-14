#![allow(unused)]

mod mlp;
use mlp::*;

fn main() {
    let mut mlp = MLP::new(LearningRate::Constant(0.01));
    
    let layer = [
        mlp.push_layer(Dense::new(1, 1, SGD::new())),
        mlp.push_layer(Dense::new(1, 1, SGD::new())),
        mlp.push_layer(Dense::new(1, 1, SGD::new())),
    ];

    mlp.connect_layer(layer[0], layer[1]);
    mlp.connect_layer(layer[0], layer[2]);
    mlp.connect_layer(layer[1], layer[2]);
}