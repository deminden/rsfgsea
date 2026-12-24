//! Argument helpers shared by the command-line tools.

use clap::builder::{PossibleValuesParser, TypedValueParser};
use rsfgsea::Keyword;

/// Accept the names of a core option enum. The command line writes `-` for `_`.
pub fn keyword<T: Keyword>() -> impl TypedValueParser<Value = T> {
    let names = T::names().map(|name| -> &'static str {
        if name.contains('_') {
            name.replace('_', "-").leak()
        } else {
            name
        }
    });
    PossibleValuesParser::new(names).map(|given| {
        T::CHOICES
            .iter()
            .find(|(name, _)| name.replace('_', "-") == given)
            .map(|(_, value)| *value)
            .expect("clap only passes on listed names")
    })
}
