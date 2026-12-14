import gzip
import shutil
import os
import sys

from isaura.const import (
    MINIO_CLOUD_AK,
    MINIO_CLOUD_SK,
    MINIO_ENDPOINT,
    MINIO_ENDPOINT_CLOUD,
    MINIO_LOCAL_AK,
    MINIO_LOCAL_SK,
)
from isaura.manage import IsauraReader

root = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.join(root))

def download_from_isaura(
    model_id: str,
    model_version: str,
    input_csv: str,
    output_path: str,
    bucket: str = "isaura-public",
    approximate: bool = False,
    compress: bool = False,
    cloud: bool = True,
) -> str:
    """Download precalculated model outputs from Isaura into output_path.

    The output file is named <model_id>_<model_version>.csv
    (e.g. eos8a4x_v1.csv), or with a .gz suffix when compress=True.

    Parameters
    ----------
    model_id : str
        Ersilia model identifier (e.g. 'eos8a4x').
    model_version : str
        Model version string (e.g. 'v1').
    input_csv : str
        Path to CSV file containing the input compounds (SMILES or InChIKey).
    output_path : str
        Destination directory for the output CSV (.gz if compress=True).
    bucket : str
        Isaura bucket name. Defaults to 'isaura-public'.
    approximate : bool
        Whether to use approximate nearest-neighbour search for unseen inputs.
    compress : bool
        If True, gzip-compress the output file. The path returned will end in .gz.
    cloud : bool
        If True (default), connect to the cloud MinIO endpoint. If False, use
        the local MinIO instance.

    Returns
    -------
    str
        Absolute path to the written output file.
    """
    filename = f"{model_id}_{model_version}.csv"
    output_csv = os.path.join(output_path, filename)

    if cloud:
        endpoint, access_key, secrete = MINIO_ENDPOINT_CLOUD, MINIO_CLOUD_AK, MINIO_CLOUD_SK
    else:
        endpoint, access_key, secrete = MINIO_ENDPOINT, MINIO_LOCAL_AK, MINIO_LOCAL_SK

    reader = IsauraReader(
        model_id=model_id,
        model_version=model_version,
        bucket=bucket,
        input_csv=input_csv,
        approximate=approximate,
        endpoint=endpoint,
        access_key=access_key,
        secrete=secrete,
    )
    reader.read(output_csv=output_csv)

    if not os.path.exists(output_csv):
        raise FileNotFoundError(
            f"Isaura returned no results for {model_id} {model_version} — output file was not written."
        )

    if compress:
        compressed_path = output_csv + ".gz"
        with open(output_csv, "rb") as f_in, gzip.open(compressed_path, "wb") as f_out:
            shutil.copyfileobj(f_in, f_out)
        os.remove(output_csv)
        return compressed_path

    return output_csv


def stream_from_isaura(
    model_id: str,
    model_version: str,
    inputs,
    batch_size: int = 20000,
    ordered: bool = False,
    bucket: str = "isaura-public",
):
    """Yield precalculated outputs from cloud Isaura in batches, without writing them to disk.

    Use this instead of :func:`download_from_isaura` when the full prediction table would not fit
    on disk or in memory (wide Representation models over the whole reference library).

    Parameters
    ----------
    model_id : str
        Ersilia model identifier (e.g. 'eos8a4x').
    model_version : str
        Major version (e.g. 'v1').
    inputs : pandas.DataFrame
        Compounds to read, with an ``input`` column of SMILES.
    batch_size : int
        Rows per yielded DataFrame.
    ordered : bool
        If False (the default), rows arrive in storage order with bounded memory and only the rows
        that were found; map them back through their ``input`` column. If True, rows follow
        ``inputs`` — use only for small requests, as Isaura buffers the whole result.
    bucket : str
        Isaura bucket name.

    Yields
    ------
    pandas.DataFrame
        ``key``, ``input`` and the model's output columns.
    """
    reader = IsauraReader(
        model_id=model_id,
        model_version=model_version,
        bucket=bucket,
        input_csv=None,
        approximate=False,
        endpoint=MINIO_ENDPOINT_CLOUD,
        access_key=MINIO_CLOUD_AK,
        secrete=MINIO_CLOUD_SK,
    )
    yield from reader.read_batched(batch_size=batch_size, df=inputs, ordered=ordered)


def stored_bytes(model_id: str, model_version: str, bucket: str = "isaura-public") -> int:
    """Total size of a model version's stored prediction chunks (Parquet) in cloud Isaura.

    This is what a full read of the model transfers, so dividing it by the read time gives the
    download speed.
    """
    from isaura.manage import IsauraInspect

    inspector = IsauraInspect(cloud=True, access="public")
    return sum(size for _, size in inspector.find_chunk_keys(bucket, model_id, model_version))
