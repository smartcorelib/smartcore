/// Transform a data matrix by replacing all categorical variables with their one-hot vector equivalents
pub mod categorical;
/// Preprocess numerical matrices.
pub mod numerical;
pub mod ordinal;
/// Encode a series (column, array) of categorical variables as one-hot vectors
pub mod series_encoder;
mod traits;
