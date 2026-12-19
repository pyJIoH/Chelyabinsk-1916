"""A pair of engraved lines, two distances in time. ASS layout in UHD pixels."""

places = {
    121: ("Магазин М. Ф. Валеева", "ул. Кирова, 104", 3.42),
    397: ("Электротеатр «Люкс»", "ул. Кирова, 112", 4.55),
    601: (
        "Христорождественский собор",
        "площадь Искусств (бывшая площадь Ярославского)",
        4.65,
    ),
    721: ("Пассаж братьев Яушевых", "ул. Труда, 92а", 3.92),
    817: ("Особняк Яушевых", "ул. Труда, 92", 4.34),
    925: ("Мост через Миасс", "Троицкий мост, ул. Кирова", 4.09),
    1033: ("Свято-Троицкая церковь", "ул. Кирова, 60а", 4.63),
}


def legends(folder, header):
    for start, (name, now, duration) in places.items():
        items = [header]

        def put(z, style, settings, text, delta=0.0):
            delay = 0.07 if start == 121 else 0.19
            items.append(
                f"Dialogue: {z},0:00:{delay + delta:05.2f},0:00:{duration:05.2f},{style},,0,0,0,,{{"
                + r"\fad(341,425)"
                + settings
                + "}"
                + text
            )

        wide = 2690 if start == 601 else (2065 if start in (721, 925) else 1752)
        if start == 601:
            name += r"  {\i1\fs126\1c&HA5D5FA&}не сохранился"
        # Feathered base for readable type over both light and dark paving.
        put(
            1,
            "Photo",
            r"\an7\pos(0,0)\1c&H100B07&\1a&H5C&\blur191\bord0\shad0\fsp0\p1",
            f"m -550 1690 l {wide} 1690 {wide + 340} 2420 -550 2420 -550 1690",
        )
        ivory = r"\1c&HE9F5FF&\3c&H14120E&\3a&H99&\4c&H0A0D0E&\4a&H66&\shad3.3\bord1.1\blur1.16"
        gold = r"\1c&HA5D5FA&\3c&H0B1008&\3a&HC4&\4c&H090E0B&\4a&H90&\shad2.2\bord1.4\blur1"
        put(3, "Today", r"\an4\pos(205,1814)\fs145\fsp.6" + ivory, name, 0.01)
        put(
            3,
            "Photo",
            r"\an4\pos(212,1966)\fs87\fsp1.25" + ivory,
            "Сегодня  ·  " + now,
            0.13,
        )
        put(
            3,
            "Photo",
            r"\an7\pos(0,0)\fsp0\p1" + gold,
            "m 212 1896 l 212 1892 295 1892 295 1896 212 1896 m 305 1894 l 314 1885 323 1894 314 1903 305 1894 m 333 1896 l 333 1892 660 1893 660 1895 333 1896",
            0.06,
        )
        (folder / f"place-{start}.ass").write_text("\n".join(items) + "\n")
