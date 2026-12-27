# What this image contains, and whose it is

**SiteLens** (the `sitelens` package and its API): MIT licence,
https://github.com/dmitriifed/sitelens.

**Building footprints and damage labels**, at
`/opt/sitelens/data/Noto_Peninsula_Damage_2_5.gpkg`, unchanged from the
published file (47,853,568 bytes, sha256
`1adf3ff883951db42728448e6f338f93c9d0343d11de11fd8274dabfc27aaf9d`):

> Vescovo, R., Adriano, B., Mas, E., Wiguna, S., Mizutani, A., Ho, C. Y.,
> Morales, J., Dong, X., Ishii, S., Ezaki, Y., Wako, K., Tanaka, S., and
> Koshimura, S. (2025). *2024 Noto Peninsula Earthquake Building Damage Visual
> Assesment*, version 2.5. Zenodo. https://zenodo.org/records/15192949
> (all versions: https://doi.org/10.5281/zenodo.11055711).
> Licence: Creative Commons Attribution 4.0 International (CC-BY 4.0).

The dataset is described in a peer-reviewed paper by the same authors:

> Vescovo, R., et al. (2025). The 2024 Noto Peninsula earthquake building
> damage dataset: multi-source visual assessment. *Earth System Science Data*,
> 17, 5259–5276. https://doi.org/10.5194/essd-17-5259-2025

The labels are the authors' interpretation of imagery. The model does not read
them; the API returns them beside its predictions as reference labels.

**Model weights**, at `/opt/sitelens/data/mobilenetv2_noto.pt` (sha256
`a2b787ca219baddfb2d1ef3a57790f9441e4ba497eb4fbef5acd50331b5935ba`): the
release `weights-v1` of the repository above. MobileNetV2 from torchvision,
pretrained on ImageNet, with a head trained on crops of GSI imagery labelled
by the dataset above. Shared under CC-BY 4.0, as the release says.

**Imagery** is not in the image. An assessment fetches orthophoto tiles from
the Geospatial Information Authority of Japan. Attribution required on
anything derived from them: Map tiles by GSI (地理院タイル),
https://maps.gsi.go.jp/.

Either file can be replaced: mount another and set `SITELENS_FOOTPRINTS` or
`SITELENS_WEIGHTS` to it. Weights with another sha256 are refused.
