from server import ROOT, versioned


def test_versioned_stamps_existing_css_and_js():
    html = versioned('<link href="/static/style.css"><script src="/static/app.js"></script>')
    mtime = (ROOT / "static" / "style.css").stat().st_mtime_ns
    assert f'/static/style.css?v={mtime}"' in html
    assert "/static/app.js?v=" in html


def test_versioned_leaves_missing_and_other_files_alone():
    html = '<script src="/static/nope.js"></script><link href="/static/fonts/Inter.woff2">'
    assert versioned(html) == html
