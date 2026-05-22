//! Tensor data type abstraction.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorDType {
    F32,
    F16,
    Bf16,
    I32,
    I16,
    I8,
    U8,
}

impl TensorDType {
    pub fn size_bytes(&self) -> usize {
        match self {
            TensorDType::F32 | TensorDType::I32 => 4,
            TensorDType::F16 | TensorDType::Bf16 | TensorDType::I16 => 2,
            TensorDType::I8 | TensorDType::U8 => 1,
        }
    }
}
