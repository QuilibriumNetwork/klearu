pub mod config;
pub mod error;
pub mod layers;
pub mod model;
pub mod preprocess;
pub mod tta;
pub mod weight;

#[cfg(feature = "sparse")]
pub mod sparse;

#[cfg(any(feature = "cuda", feature = "hip"))]
pub mod gpu;

pub use config::{DaViTConfig, ViTConfig, QwenVisionConfig, ConvNextConfig, SwinConfig, HieraConfig};
pub use error::{VisionError, Result};
pub use model::DaViTModel;
pub use model::vit::ViTModel;
pub use model::qwen_vision::QwenVisionEncoder;
pub use model::convnext::ConvNextModel;
pub use model::swin::SwinModel;
pub use model::hiera::HieraModel;
pub use model::eva02::EVA02Model;
pub use model::jepa::{
    IJepaConfig, IJepaModel, JepaConfig, JepaLinear, JepaModel, LeJepaConfig, LeJepaModel,
    MixedLeechStats, QuantizationReport, Rope3d, Rope3dConvention, SigRegProjector, VJepa2Config,
    VJepa2Model, VJepa2Predictor,
};
pub use weight::{
    load_ijepa_model, load_jepa_from_dir, load_lejepa_model, load_vjepa2_model,
};
pub use preprocess::PreprocessConfig;
