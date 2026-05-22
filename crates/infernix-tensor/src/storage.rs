//! Tensor storage backends — CPU.

use crate::cpu::CpuStorage;

#[derive(Debug)]
pub enum Storage {
    Cpu(CpuStorage),
}

impl Storage {
    pub fn len(&self) -> usize {
        match self {
            Storage::Cpu(s) => s.len(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn device_name(&self) -> &str {
        match self {
            Storage::Cpu(_) => "cpu",
        }
    }
}
