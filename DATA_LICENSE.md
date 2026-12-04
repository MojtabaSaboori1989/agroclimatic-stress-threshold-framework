# Data sources and reuse terms

The [MIT License](LICENSE) applies to the author-owned software and associated
documentation. It does not grant rights to third-party agricultural or climate
data. Data reuse is subject to the original providers' applicable terms,
including attribution and any dataset-specific conditions.

## Case-study datasets

The files under `countries/Finland/master_datasets/` and
`countries/Netherlands/master_datasets/` contain prepared annual province-year
records for the case studies, not the original daily gridded observations.

| Country | Source and content | Provider's general reuse terms |
|---|---|---|
| Finland | Natural Resources Institute Finland (Luke): potato yield and harvested area, 1999–2022 | [Statistics terms of use](https://www.luke.fi/en/statistics/about-statistics/terms-of-use-statistics) (CC BY 4.0 unless otherwise indicated) |
| Finland | Finnish Meteorological Institute (FMI): daily gridded precipitation and temperature used to derive agroclimatic indicators | [Open data licence](https://en.ilmatieteenlaitos.fi/open-data-licence) (CC BY 4.0 for the open data service) |
| Netherlands | Statistics Netherlands (CBS): potato yield and harvested area, 1994–2022 | [Copyright and reuse policy](https://www.cbs.nl/en-gb/about-us/website/copyright) (CC BY 4.0 unless otherwise indicated) |
| Netherlands | Royal Netherlands Meteorological Institute (KNMI): daily gridded precipitation and temperature used to derive agroclimatic indicators | [Data platform fair use and licence policy](https://developer.dataplatform.knmi.nl/fair-use) (licence specified per dataset; most are CC BY 4.0) |

The annual master workbooks combine agricultural records and derived monthly
climate indices. When reusing them, credit the relevant original providers,
identify the underlying datasets and their applicable licences, cite this
repository for the processed materials, and indicate any further modifications.

The [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/) requires
appropriate attribution, a link to the licence and an indication of changes.
The general provider policies listed above are not a substitute for checking
the exact source dataset terms. No new blanket licence over third-party data
is granted by this notice.

## Example data

- `input_data/Template_Independent_Analysis.xlsx`,
  `input_data/Template_Pooled_Analysis.xlsx`,
  `examples/example_independent_no_area.csv` and
  `examples/example_mixed_master.csv` contain synthetic demonstration records,
  not observations. They illustrate input formats and must not be used as
  empirical research evidence. No separate data licence is asserted here.
- `input_data/FIN_Potato_national.xlsx` contains real annual national potato
  yield and agroclimatic indicators for Finland (1961–2022). Its source-data
  attribution and dataset-specific reuse terms require confirmation before
  public redistribution. The source providers of the regional case-study
  workbooks should not be assumed to be the providers of this example.

## Attribution and redistribution

For real-data files, retain source attribution and comply with the applicable
original licences. Exact dataset identifiers, source versions or access dates
and any exceptions should be confirmed before public redistribution.
If redistribution is not permitted, obtain the data from the original provider
and prepare compatible annual inputs using the documented schema.

See [CITATION.cff](CITATION.cff) for citation of the software.
