//! Named option values shared by the CLI, the Python and R bindings, and the
//! on-disk decor cache. Each option enum lists its spellings exactly once.

/// An option value that is selected by name.
pub trait Keyword: Copy + Send + Sync + 'static {
    /// Accepted spellings, in the order they are listed to the user.
    const CHOICES: &'static [(&'static str, Self)];

    fn names() -> impl Iterator<Item = &'static str> {
        Self::CHOICES.iter().map(|(name, _)| *name)
    }

    fn from_name(value: &str) -> Option<Self> {
        Self::CHOICES
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(value))
            .map(|(_, choice)| *choice)
    }

    /// Parse `value`, naming the option as `label` in the error message.
    fn parse_as(label: &str, value: &str) -> Result<Self, String> {
        Self::from_name(value).ok_or_else(|| {
            format!(
                "Invalid {label} '{}'. Expected one of: {}.",
                value.to_lowercase(),
                Self::names().collect::<Vec<_>>().join(", ")
            )
        })
    }
}

/// Implement `Keyword`, `Display` and `FromStr` for a fieldless enum.
///
/// Variants listed after `hidden` can be displayed but not selected by name.
macro_rules! keyword_enum {
    ($ty:ident as $label:literal {
        $($variant:ident = $name:literal),+ $(,)?
        $(; hidden $($hidden:ident = $hidden_name:literal),+ $(,)?)?
    }) => {
        impl $crate::keyword::Keyword for $ty {
            const CHOICES: &'static [(&'static str, Self)] = &[$(($name, Self::$variant)),+];
        }

        impl std::fmt::Display for $ty {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str(match self {
                    $(Self::$variant => $name,)+
                    $($(Self::$hidden => $hidden_name,)+)?
                })
            }
        }

        impl std::str::FromStr for $ty {
            type Err = String;

            fn from_str(value: &str) -> Result<Self, Self::Err> {
                <Self as $crate::keyword::Keyword>::parse_as($label, value)
            }
        }
    };
}

pub(crate) use keyword_enum;

#[cfg(test)]
mod tests {
    use super::Keyword;
    use crate::core::{DecorRedundancy, DecorWeightFormula, ScoreType};
    use crate::rng_compat::RSampleKind;

    #[test]
    fn names_round_trip_and_ignore_case() {
        for (name, value) in ScoreType::CHOICES {
            assert_eq!(value.to_string(), *name);
            assert_eq!(name.to_uppercase().parse::<ScoreType>().unwrap(), *value);
        }
        assert_eq!(
            RSampleKind::from_name("rounding"),
            Some(RSampleKind::Rounding)
        );
    }

    #[test]
    fn errors_name_the_option_and_list_the_choices() {
        assert_eq!(
            DecorRedundancy::parse_as("decor.redundancy", "Max").unwrap_err(),
            "Invalid decor.redundancy 'max'. Expected one of: positive_mean, abs_mean."
        );
        assert_eq!(
            "power-retention".parse::<DecorWeightFormula>().unwrap_err(),
            "Invalid decor weight formula 'power-retention'. Expected one of: raw-rational, exp-scaled, threshold-rational."
        );
    }
}
