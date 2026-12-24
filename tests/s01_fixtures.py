"""Reference PDF with comparable views, a detail, a section and a rotated page."""


def _text(x, y, value):
    return f"BT /F1 10 Tf {x} {y} Td ({value}) Tj ET\n"


def _dimension(x, y, length, value):
    return (f"0.20 w {x} {y} m {x + length} {y} l S\n"
            f"{x} {y - 4} m {x} {y + 15} l S\n"
            f"{x + length} {y - 4} m {x + length} {y + 15} l S\n"
            + _text(x + 40, y + 2, value))


def _page(contents, rotation=0):
    return (f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 600 500] /Rotate {rotation} "
            f"/Resources << /Font << /F1 7 0 R >> >> /Contents {contents} 0 R >>").encode("ascii")


def _stream(contents):
    data = contents.encode("ascii")
    return f"<< /Length {len(data)} >>\nstream\n".encode("ascii") + data + b"\nendstream"


def reference_pdf(*, front_value="250"):
    first = ("1.2 w 85 326 140 63 re S\n1.2 w 85 150 140 70 re S\n"
             "1.2 w 390 329 100 50 re S\n1.2 w 390 80 110 40 re S\n"
             "[4 3] 0 d 116 167 m 200 167 l S [] 0 d\n"
             "[5 2 1 2] 0 d 150 158 m 150 212 l S [] 0 d\n"
             + _dimension(85, 310, 140, front_value) + _dimension(85, 136, 140, "250")
             + _text(115, 401, "FRONT VIEW") + _text(111, 233, "TOP VIEW")
             + _text(403, 396, "DETAIL B 1:2") + _text(405, 138, "SECTION A-A")
             + _text(450, 38, "SCALE: 1:5") + _text(450, 16, "DRAWING NO") + _text(455, 8, "99999"))
    second = "1 0 0 RG 6 w 90 150 120 50 re S\n0 0 0 RG\n" + _text(350, 400, "PAGE TWO")
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>", b"<< /Type /Pages /Kids [3 0 R 4 0 R] /Count 2 >>",
               _page(5), _page(6, rotation=90), _stream(first), _stream(second),
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>"]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for i, obj in enumerate(objects, 1):
        offsets.append(len(pdf))
        pdf.extend(f"{i} 0 obj\n".encode("ascii") + obj + b"\nendobj\n")
    xref = len(pdf)
    pdf.extend(f"xref\n0 {len(offsets)}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(f"trailer\n<< /Size {len(offsets)} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode("ascii"))
    return bytes(pdf)
