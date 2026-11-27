from ink_iter.ct import _s3_url


def test_s3_url_forms():
    k = "PHerc1218/volumes/20250521120456-8.640um-1.2m-116keV-masked.zarr/0"
    assert _s3_url(f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/{k}") == \
        f"s3://vesuvius-challenge-open-data/{k}"
    assert _s3_url(f"https://vesuvius-challenge-open-data.s3.amazonaws.com/{k}/") == \
        f"s3://vesuvius-challenge-open-data/{k}"
    assert _s3_url(f"https://s3.us-east-1.amazonaws.com/vesuvius-challenge-open-data/{k}") == \
        f"s3://vesuvius-challenge-open-data/{k}"
    assert _s3_url(f"s3://vesuvius-challenge-open-data/{k}") == f"s3://vesuvius-challenge-open-data/{k}"
    assert _s3_url("https://dl.ash2txt.org/some/volume.zarr/0") is None
