import io

from PIL import Image


def _open(png: bytes) -> Image.Image:
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    return Image.open(io.BytesIO(png))


def test_pdf_renders_one_image_per_page_up_to_the_limit(corpus):
    from cascade.render import render_pages

    pages = render_pages(corpus / "invoice_native.pdf", max_pages=4, dpi=72, max_long_edge=5000)
    assert len(pages) == 2
    assert render_pages(corpus / "invoice_native.pdf", max_pages=1, dpi=72, max_long_edge=5000)[0] == pages[0]


def test_long_edge_is_capped(corpus):
    from cascade.render import render_pages

    img = _open(render_pages(corpus / "invoice_native.pdf", max_pages=1, dpi=300, max_long_edge=500)[0])
    assert max(img.size) == 500


def test_an_image_file_gives_one_rgb_png(tmp_path):
    from cascade.render import render_pages

    path = tmp_path / "scan.jpg"
    Image.new("CMYK", (120, 80)).save(path)
    pages = render_pages(path, max_pages=4, dpi=150, max_long_edge=1600)
    assert len(pages) == 1
    img = _open(pages[0])
    assert img.mode == "RGB" and img.size == (120, 80)


def test_formats_without_a_page_image_give_none(corpus):
    from cascade.render import render_pages

    assert render_pages(corpus / "salary_slip.docx", 4, 150, 1600) == []
    assert render_pages(corpus / "contract.txt", 4, 150, 1600) == []


def test_extract_cascade_render_and_demo_render_enter_pymupdf_one_thread_at_a_time(corpus, cfg, monkeypatch):
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    import fitz

    from baseline.extract import extract
    from cascade.render import render_pages
    from demo import server

    real, mu = fitz.open, threading.Lock()
    inside, peak = [0], [0]

    def slow_open(*args, **kwargs):
        with mu:
            inside[0] += 1
            peak[0] = max(peak[0], inside[0])
        time.sleep(0.2)  # long enough that callers without the lock would overlap here
        with mu:
            inside[0] -= 1
        return real(*args, **kwargs)

    monkeypatch.setattr(fitz, "open", slow_open)
    pdf = corpus / "invoice_native.pdf"
    calls = [lambda: extract(pdf, cfg), lambda: render_pages(pdf, 1, 72, 500), lambda: server.render_pages(pdf)]
    with ThreadPoolExecutor(len(calls)) as pool:
        assert all(f.result() for f in [pool.submit(c) for c in calls])
    assert peak[0] == 1


def _tiff(tmp_path, frames):
    path = tmp_path / "frames.tif"
    images = [Image.new("RGB", (60, 40), "white") for _ in range(frames)]
    images[0].save(path, save_all=True, append_images=images[1:])
    return path


def test_a_multi_frame_tiff_gives_frame_zero_by_default(tmp_path):
    from cascade.render import render_pages

    assert len(render_pages(_tiff(tmp_path, 3), max_pages=4, dpi=150, max_long_edge=1600)) == 1


def test_multi_frame_renders_every_frame_up_to_the_limit(tmp_path):
    from cascade.render import render_pages

    assert len(render_pages(_tiff(tmp_path, 3), max_pages=2, dpi=150, max_long_edge=1600, multi_frame=True)) == 2
