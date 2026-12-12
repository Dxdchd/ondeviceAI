"""Colab의 공개 입력 자료를 checksum 검증 후 준비한다."""


def prepare_assets(project_root):
    from pathlib import Path
    from concurrent.futures import ThreadPoolExecutor
    import requests, hashlib, tarfile, shutil, time
    from .runtime import fetch_checkpoint, reference
    assets = Path(project_root) / "inputs"
    assets.mkdir(parents=True, exist_ok=True)
    def download_asset(name, url, algorithm, expected):
        path = assets / name
        def digest(p):
            h = hashlib.new(algorithm)
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(8 * 1024**2), b""):
                    h.update(chunk)
            return h.hexdigest()
        if path.exists() and digest(path) == expected:
            print("VERIFIED_EXISTING", name, flush=True)
            return path
        part = Path("/content") / (name + ".part")
        with requests.get(url, stream=True, timeout=(30,120)) as response:
            response.raise_for_status()
            with part.open("wb") as stream:
                for chunk in response.iter_content(8 * 1024**2):
                    stream.write(chunk)
        assert digest(part) == expected, name
        shutil.copy2(part, path)
        print("DOWNLOADED_VERIFIED", name, path.stat().st_size, flush=True)
        return path
    def prepare_cub():
        path = download_asset("CUB_200_2011.tgz", "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1&fresh=" + str(int(time.time())), "md5", "97eceeb196236b17998738112f37df78")
        with tarfile.open(path) as archive:
            archive.extractall("/content", filter="data")
        print("CUB_EXTRACTED", flush=True)
    def prepare_b0():
        cached = assets / "b0_original.pth"
        if cached.exists() and hashlib.sha256(cached.read_bytes()).hexdigest() == reference()["teachers"]["B0"]["sha256"]:
            print("B0_VERIFIED_EXISTING", flush=True)
            return
        path = fetch_checkpoint(reference()["teachers"]["B0"], "/content/cub_followup_cache")
        shutil.copy2(path, assets / "b0_original.pth")
        print("B0_VERIFIED", flush=True)
    def prepare_tiny():
        return download_asset("tiny_timm_lvd1689m.safetensors", "https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m/resolve/39c7bb32f83c11bbb13cb23058f8852a4dac88ed/model.safetensors", "sha256", "a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f")
    with ThreadPoolExecutor(max_workers=3) as pool:
        pending = {name: pool.submit(fn) for name, fn in [("CUB",prepare_cub),("B0",prepare_b0),("Tiny",prepare_tiny)]}
        for name, task in pending.items():
            try:
                task.result()
            except Exception as exc:
                raise RuntimeError(f"{name} 입력 준비에 실패했습니다.") from exc
    print("ASSET_PREPARATION_DONE", flush=True)
