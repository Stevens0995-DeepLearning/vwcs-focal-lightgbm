# Provenance and reuse

The authors' original software is distributed under the [MIT License](LICENSE). The license file is unchanged from GitHub tag v1.0.1. Statements inside the historical archives about a pending choice of license predate that release. The MIT license for the authors' code does not relicense CMS inputs, third-party material or model outputs as software.

## Sources

- U.S. Centers for Medicare & Medicaid Services (CMS), [Nursing Homes](https://data.cms.gov/provider-data/topics/nursing-homes/) and [historical archives](https://data.cms.gov/provider-data/archived-data/nursing-homes). Consult CMS terms for the respective files, attribute the source and respect applicable conditions on reuse.
- The temporal module uses the annual ZIPs for 2021, 2022 and 2023. See [annual hashes](temporal/annual.json), [snapshot inventory](temporal/expected/sources.json) and [event checks](temporal/expected/event_audit.json). The three annual ZIPs are not redistributed here. Public CMS files may change; file hashes identify the inputs used for this analysis.
- The original fixed benchmark has 14,700 facilities and 16 inputs: five observed predictors, eight label-conditioned indicators and three constant missingness flags. See the older core ZIP's data/cms_source_inventory.csv, splits, and field definitions. Its facility-level data include provider IDs and some public contact information. Historical snapshots can contain machine-specific paths. Use the documented entry points instead of running source snapshots in place.
- The 2024–2025 comparison in the earlier archive shares records with benchmark development. The new temporal analysis uses separate development and evaluation outcome windows; some institutions recur across dates. No resident-level records are needed. The newly exported replay matrices contain a common row permutation, binary outcomes, subgroup flags and model outputs; they do not include provider IDs, geographic fields or a linking key.

The outcomes are defined by recorded regulatory penalties. The benchmark, scores, subgroup designations and decision scenarios are study constructs, not official CMS classifications or instructions for inspecting a particular facility. Cite the software version and the underlying CMS sources separately.
