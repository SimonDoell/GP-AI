pub enum LearningRate {
    Constant(f32),
    Exponential{start: f32, end: f32, pow: f32, steps: usize},
}

impl LearningRate {
    pub fn get_current(lr: LearningRate, step: usize) -> f32 {
        match lr {
            LearningRate::Constant(lr) => {lr},
            LearningRate::Exponential { start, end, pow, steps } => {
                let mut p = (step as f32 / steps as f32).clamp(0.0, 1.0);
                p = p.powf(pow);
                start + (end - start) * p
            }
        }
    }
}