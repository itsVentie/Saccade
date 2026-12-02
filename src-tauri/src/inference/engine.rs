use anyhow::{anyhow, Result};
use ndarray::{Array4, ArrayD};
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::Tensor;
use std::collections::HashSet;

#[derive(Debug, Clone)]
pub struct InferenceOutput {
    pub name: String,
    pub shape: Vec<i64>,
    pub data: Vec<f32>,
}

pub struct InferenceEngine {
    session: Session,
}

impl InferenceEngine {
    pub fn new(model_path: &str) -> Result<Self> {
        let builder =
            Session::builder().map_err(|e| anyhow!("Failed to initialize SessionBuilder: {e}"))?;

        let session = builder
            .with_optimization_level(GraphOptimizationLevel::Level3)
            .map_err(|e| anyhow!("Failed to set optimization level: {e}"))?
            .with_intra_threads(4)
            .map_err(|e| anyhow!("Failed to set intra threads: {e}"))?
            .commit_from_file(model_path)
            .map_err(|e| anyhow!("Failed to load model from file '{model_path}': {e}"))?;

        Ok(Self { session })
    }

    pub fn input_names(&self) -> Vec<String> {
        self.session
            .inputs()
            .iter()
            .map(|input| input.name().to_owned())
            .collect()
    }

    pub fn output_names(&self) -> Vec<String> {
        self.session
            .outputs()
            .iter()
            .map(|output| output.name().to_owned())
            .collect()
    }

    pub fn run_inference_named(
        &mut self,
        input_tensors: Vec<(String, ArrayD<f32>)>,
    ) -> Result<Vec<InferenceOutput>> {
        if input_tensors.is_empty() {
            return Err(anyhow!("At least one input tensor is required"));
        }

        let expected_inputs = self.input_names();
        let mut seen_inputs = HashSet::with_capacity(input_tensors.len());
        let mut ort_inputs = Vec::with_capacity(input_tensors.len());

        for (name, input_tensor) in input_tensors {
            if name.trim().is_empty() {
                return Err(anyhow!("Input tensor name cannot be empty"));
            }

            if !expected_inputs.contains(&name) {
                return Err(anyhow!(
                    "Unknown ONNX input '{name}'. Expected inputs: {}",
                    expected_inputs.join(", ")
                ));
            }

            if !seen_inputs.insert(name.clone()) {
                return Err(anyhow!("Duplicate ONNX input name: '{name}'"));
            }

            let shape = input_tensor.shape().to_vec();
            let data = input_tensor.into_raw_vec();

            let ort_input = Tensor::from_array((shape, data))
                .map_err(|e| anyhow!("Failed to create input tensor '{name}': {e}"))?;

            ort_inputs.push((name, ort_input));
        }

        let outputs = self
            .session
            .run(ort_inputs)
            .map_err(|e| anyhow!("Inference execution failed: {e}"))?;

        let mut results = Vec::with_capacity(outputs.len());

        for (name, output) in outputs.iter() {
            let (shape, slice) = output
                .try_extract_tensor::<f32>()
                .map_err(|e| anyhow!("Failed to extract output tensor '{name}': {e}"))?;

            results.push(InferenceOutput {
                name: name.to_owned(),
                shape: shape.iter().copied().collect(),
                data: slice.to_vec(),
            });
        }

        Ok(results)
    }

    pub fn run_inference(&mut self, input_tensor: Array4<f32>) -> Result<Vec<Vec<f32>>> {
        let input_names = self.input_names();

        if input_names.len() != 1 {
            return Err(anyhow!(
                "run_inference() supports exactly one input, \
                 but model declares {} inputs: {}. \
                 Use run_inference_named() instead.",
                input_names.len(),
                input_names.join(", ")
            ));
        }

        let input_name = input_names
            .into_iter()
            .next()
            .ok_or_else(|| anyhow!("Model has no inputs"))?;

        let outputs = self.run_inference_named(vec![(input_name, input_tensor.into_dyn())])?;

        Ok(outputs.into_iter().map(|output| output.data).collect())
    }
}
