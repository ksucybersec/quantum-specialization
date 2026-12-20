"""The window's four appearances: Light or Dark, each with Standard or Distinct colors.

Every color the window paints comes from here; nothing else hard-codes one. Colors are named by what they mean
(series 1, the Modbus frame box, a dropped-frame count), so a painter asks for a role, never a hex value.

Surfaces, text, borders, the primary action, the selected surface, the cable and the focus blue follow the user's
design handoff (design/ui-refresh, section 5) and are shared by both color sets. The scientific colors (protocol, pulse,
series, held, queue, drop, Eve) follow council/edu/08-plan-refined.md (Sol, 2026-10-05) and are kept per color set.
Standard keeps the familiar hues. Distinct colors
starts from the blue, orange and green families of Okabe and Ito's palette and moves hue and lightness until every
group of colors that can appear together stays at least 10 CIEDE2000 apart in normal vision and under simulated
protanopia, deuteranopia and tritanopia (Machado et al. 2009, severity 1.0), and all text reaches 4.5:1 and all
meaningful marks 3:1 against what they sit on. ``colormath`` holds the arithmetic; the appearance self-test checks
every pair. Letters on frame and pulse boxes, line patterns and words carry the same information as the colors.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple


APPEARANCES = ("light", "dark")
COLOR_SETS = ("standard", "distinct")
COLOR_SET_LABELS = {"standard": "Standard", "distinct": "Distinct colors"}
APPEARANCE_LABELS = {"light": "Light mode", "dark": "Dark mode"}
HEADING_TITLE = 1.5          # an experiment or lab title, times the body text size (bold)
HEADING_SECTION = 1.2        # a section or panel heading, times the body text size (bold)
PROTOCOLS = ("modbus", "dnp3", "iec104", "goose")
PULSE_KINDS = ("key", "sampled", "discarded", "inconclusive", "lost", "bell", "monitor", "decoy", "unknown")
BAND_ALPHA = 45                                          # outcome band: the pulse kind's fill over Base


@dataclass(frozen=True)
class Theme:
    appearance: str
    colors: str
    # surfaces and text
    window: str                                          # window background
    base: str                                            # main panel
    alt_base: str                                        # raised surface (alternate rows)
    button: str                                          # raised surface (buttons)
    border: str                                          # thin borders and separators
    text: str
    muted: str                                           # placeholder and secondary text
    disabled_text: str                                   # text of a disabled control (dimmer than muted, still legible)
    primary: str                                         # primary action (Run, Play)
    primary_text: str
    primary_edge: str                                    # the primary action's outline, so its edge shows on any surface
    highlight: str                                       # selected surface
    highlight_text: str                                  # text on the selected surface (the main text color)
    focus: str                                           # focus and active blue
    header: Tuple[str, str]                              # header strip gradient, top to bottom
    header_text: str
    run: Tuple[str, str]                                 # primary action gradient, top to bottom
    disabled_highlight: str
    disabled_highlight_text: str
    tooltip_base: str
    tooltip_text: str
    link: str
    link_visited: str
    bevel: Tuple[str, str, str, str, str]                # Light, Midlight, Mid, Dark, Shadow
    # figure
    series: Tuple[str, str, str, str, str]
    bars: str                                            # a single-run bar chart's bars (the scientific accent)
    marker: str                                          # reference lines
    marker_text: str
    held: str                                            # held bars and their outline
    # network view
    protocol: Tuple[Tuple[str, str, str], ...]           # (protocol, fill, letter)
    queue_fill: str
    queue_text: str
    queue_capsule: str
    drop: str
    cable: str                                           # network cables and queue tie lines
    selection_in: str
    selection_out: str
    hex_fill: str
    hex_text: str
    # stepper
    pulse: Tuple[Tuple[str, str, str], ...]              # (kind, fill, letter); "unknown" is the fallback
    current_outline: str
    eve: str
    _index: Dict[str, Tuple[str, str]] = field(default_factory=dict, compare=False, repr=False)

    def __post_init__(self):
        idx = {f"proto:{p}": (f, l) for p, f, l in self.protocol}
        idx.update({f"pulse:{k}": (f, l) for k, f, l in self.pulse})
        object.__setattr__(self, "_index", idx)

    @property
    def key(self) -> Tuple[str, str]:
        return self.appearance, self.colors

    @property
    def dark(self) -> bool:
        return self.appearance == "dark"

    @property
    def good(self) -> str:
        """Text color for 'Correct': green in Standard (a dark green on Light), the blue of the links in Distinct colors,
        so the pair stays apart for every kind of color vision. Always shown with the word, never as color alone."""
        if self.colors == "distinct":
            return self.link
        return "#63C77D" if self.dark else "#1B6A35"

    @property
    def bad(self) -> str:
        """Text color for 'Not correct': the same red as a dropped-frame count. Never gold, and always with the word."""
        return self.drop

    def protocol_colors(self, protocol: str) -> Tuple[str, str]:
        """(fill, letter) for a protocol's frame boxes; an unknown protocol gets the pulse fallback pair."""
        return self._index.get(f"proto:{protocol}", self._index["pulse:unknown"])

    def pulse_colors(self, kind: str) -> Tuple[str, str]:
        """(fill, letter) for a pulse kind; ``sifted`` is the same teaching category as ``key``."""
        if kind == "sifted":
            kind = "key"
        return self._index.get(f"pulse:{kind}", self._index["pulse:unknown"])

    def qpalette(self):
        """A fresh QPalette for this theme (Active and Inactive alike; Disabled greys the text roles)."""
        from PySide6.QtGui import QColor, QPalette
        pal = QPalette()
        R = QPalette.ColorRole
        roles = {
            R.Window: self.window, R.WindowText: self.text, R.Base: self.base, R.AlternateBase: self.alt_base,
            R.Button: self.button, R.ButtonText: self.text, R.Text: self.text, R.PlaceholderText: self.muted,
            R.ToolTipBase: self.tooltip_base, R.ToolTipText: self.tooltip_text, R.Highlight: self.highlight,
            R.HighlightedText: self.highlight_text, R.Link: self.link, R.LinkVisited: self.link_visited,
            R.BrightText: "#FFFFFF", R.Light: self.bevel[0], R.Midlight: self.bevel[1], R.Mid: self.bevel[2],
            R.Dark: self.bevel[3], R.Shadow: self.bevel[4],
        }
        if hasattr(R, "Accent"):
            roles[R.Accent] = self.focus
        for group in (QPalette.ColorGroup.Active, QPalette.ColorGroup.Inactive, QPalette.ColorGroup.Disabled):
            for role, hx in roles.items():
                pal.setColor(group, role, QColor(hx))
        dis = QPalette.ColorGroup.Disabled
        for role in (R.WindowText, R.Text, R.ButtonText, R.ToolTipText, R.Link, R.LinkVisited):
            pal.setColor(dis, role, QColor(self.disabled_text))
        pal.setColor(dis, R.Highlight, QColor(self.disabled_highlight))
        pal.setColor(dis, R.HighlightedText, QColor(self.disabled_highlight_text))
        return pal

    @staticmethod
    def _gradient(top: str, bottom: str) -> str:
        return f"qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {top}, stop:1 {bottom})"

    def primary_css(self, widget: str = "QPushButton", py: int = 4, px: int = 12) -> str:
        """Style sheet for one primary-action button (Run, Play): the amber or yellow gradient with its own text,
        a distinct pressed, hover, keyboard-focus and disabled look. Set on the button itself, never window-wide.
        ``widget`` is the Qt class name it is for (a toolbar's Run is a QToolButton); ``py``, ``px`` its padding."""
        g, w = self._gradient(*self.run), widget
        return (f"{w} {{ background: {g}; color: {self.primary_text}; border: 1px solid {self.primary_edge};"
                f" border-radius: 4px; padding: {py}px {px}px; }}"
                f"{w}:hover {{ border: 2px solid {self.primary_edge}; padding: {py - 1}px {px - 1}px; }}"
                f"{w}:pressed {{ background: {self.run[1]}; }}"
                f"{w}:focus {{ border: 2px solid {self.focus}; padding: {py - 1}px {px - 1}px; }}"
                f"{w}:disabled {{ background: {self.button}; color: {self.disabled_text};"
                f" border: 1px solid {self.border}; }}")

    def button_css(self) -> str:
        """Style sheet for the ordinary buttons of a panel (the slide controls, the chat bar): the raised surface, a thin
        border, the selected surface when switched on, and a focus-blue border (hover: a thin one) so a keyboard user
        sees where they are. Set on the button itself; a text size change sets it again so the button takes the new font."""
        return (f"QPushButton {{ background: {self.button}; color: {self.text}; border: 1px solid {self.border};"
                f" border-radius: 4px; padding: 3px 12px; }}"
                f"QPushButton:hover {{ border: 1px solid {self.focus}; }}"
                f"QPushButton:pressed, QPushButton:checked {{ background: {self.highlight}; color: {self.highlight_text};"
                f" border: 1px solid {self.focus}; }}"
                f"QPushButton:focus {{ border: 2px solid {self.focus}; padding: 2px 11px; }}"
                f"QPushButton:disabled {{ background: {self.button}; color: {self.disabled_text};"
                f" border: 1px solid {self.border}; }}")

    def header_css(self) -> str:
        """Style sheet for the header strip (the menu bar's row, or a toolbar of its own): the gradient, light text,
        and buttons whose chosen state is drawn as the selected surface with a focus-colored edge."""
        host = "QToolBar#headerStrip, QMenuBar#headerStrip"
        return (f"{host} {{ background: {self._gradient(*self.header)}; color: {self.header_text}; border: none;"
                f" margin: 0px; padding: 0px 6px; spacing: 4px; }}"
                f"QMenuBar#headerStrip::item {{ background: transparent; color: {self.header_text}; padding: 3px 10px;"
                f" border-radius: 4px; }}"
                f"QMenuBar#headerStrip::item:selected {{ background: {self.highlight}; color: {self.highlight_text}; }}"
                f"#headerStrip QLabel, #headerTitle {{ background: transparent; color: {self.header_text}; }}"
                f"#headerStrip QToolButton, #headerChoice QToolButton {{ background: transparent; color: {self.header_text};"
                f" border: 1px solid transparent; border-radius: 4px; padding: 0px 10px; }}"
                f"#headerStrip QToolButton:hover, #headerChoice QToolButton:hover {{ border: 1px solid {self.header_text}; }}"
                f"#headerStrip QToolButton:checked, #headerChoice QToolButton:checked {{ background: {self.highlight};"
                f" color: {self.highlight_text}; border: 1px solid {self.focus}; }}")

    def toolbar_css(self) -> str:
        """Style sheet for the Run and view toolbars: compact buttons (8 px unit rhythm) whose chosen state is the
        selected surface with a focus-colored edge."""
        bar = "QToolBar#Main, QToolBar#View"
        return (f"{bar} {{ border: none; margin: 0px; padding: 0px 4px; spacing: 2px; }}"
                "QToolBar#Main QToolButton, QToolBar#View QToolButton { border: 1px solid transparent; border-radius: 4px;"
                " padding: 1px 6px; }"
                f"QToolBar#Main QToolButton:hover, QToolBar#View QToolButton:hover {{ border: 1px solid {self.border}; }}"
                f"QToolBar#Main QToolButton:checked, QToolBar#View QToolButton:checked {{ background: {self.highlight};"
                f" color: {self.highlight_text}; border: 1px solid {self.focus}; }}"
                f"QToolBar#Main QToolButton:disabled, QToolBar#View QToolButton:disabled {{ color: {self.disabled_text}; }}")

    def html_css(self, text_pt: Optional[int] = None) -> str:
        """Style for rich-text panels: Qt does not apply the palette's link colors to rich text. With ``text_pt`` the
        headings are sized from it: titles (h2) 1.5 times the text, section headings (h3) 1.2 times, both bold."""
        css = f"a {{ color: {self.link}; }} .muted {{ color: {self.muted}; }}"
        if text_pt:
            css += (f" h2 {{ font-size: {text_pt * HEADING_TITLE:g}pt; font-weight: bold; }}"
                    f" h3 {{ font-size: {text_pt * HEADING_SECTION:g}pt; font-weight: bold; }}")
        return css


_LIGHT = dict(window="#F2F7FC", base="#FFFFFF", alt_base="#E8F1FA", button="#E8F1FA", border="#B8CCDF", text="#14264A",
              muted="#566982", disabled_text="#73849A", primary="#FFD12F", primary_text="#10254A", primary_edge="#8A6200",
              highlight="#D4EAFF", highlight_text="#14264A", focus="#0873E3",
              header=("#0869D0", "#0349AB"), header_text="#FFFFFF", run=("#FFE578", "#FFD12B"),
              disabled_highlight="#E6EDF4", disabled_highlight_text="#566982",
              tooltip_base="#E8F1FA", tooltip_text="#14264A", link="#0056AC", link_visited="#6A1B9A",
              bevel=("#FFFFFF", "#E8F1FA", "#B8CCDF", "#7F96AD", "#33475E"),
              queue_text="#14264A", queue_capsule="#F2F7FC", drop="#A43D30", cable="#526C84",
              selection_in="#FFFFFF", selection_out="#14264A", current_outline="#14264A", eve="#A43D30")
_DARK = dict(window="#071420", base="#0B1C2A", alt_base="#112C40", button="#112C40", border="#254860", text="#EEF6FC",
             muted="#AEC5D7", disabled_text="#7F97AA", primary="#FFBD29", primary_text="#152334", primary_edge="#FFD770",
             highlight="#103C60", highlight_text="#EEF6FC", focus="#50B5EF",
             header=("#122C41", "#081622"), header_text="#EEF6FC", run=("#FFCC49", "#F5AA12"),
             disabled_highlight="#1B3C57", disabled_highlight_text="#AEC5D7",
             tooltip_base="#112C40", tooltip_text="#EEF6FC", link="#81ACFF", link_visited="#D9A4E8",
             bevel=("#2D5673", "#1F4058", "#254860", "#030B12", "#01060A"),
             queue_text="#EEF6FC", queue_capsule="#071420", drop="#FF8E83", cable="#31C6E6",
             selection_in="#0B1C2A", selection_out="#EEF6FC", current_outline="#EEF6FC", eve="#FF8E83")

THEMES: Dict[Tuple[str, str], Theme] = {
    ("light", "standard"): Theme(
        "light", "standard", bars="#1F77B4",
        series=("#1F77B4", "#D62728", "#2CA02C", "#9467BD", "#8C564B"), marker="#A45C00", marker_text="#A45C00",
        held="#565656",
        protocol=(("modbus", "#1F77B4", "#FFFFFF"), ("dnp3", "#2CA02C", "#000000"), ("iec104", "#D62728", "#FFFFFF"),
                  ("goose", "#9467BD", "#000000")),
        queue_fill="#A55D00", hex_fill="#A55D00", hex_text="#FFFFFF",
        pulse=(("key", "#2E7D32", "#FFFFFF"), ("sampled", "#A55D00", "#FFFFFF"), ("discarded", "#707070", "#FFFFFF"),
               ("inconclusive", "#646464", "#FFFFFF"), ("lost", "#5D4037", "#FFFFFF"), ("bell", "#6A1B9A", "#FFFFFF"),
               ("monitor", "#1565C0", "#FFFFFF"), ("decoy", "#526D79", "#FFFFFF"), ("unknown", "#333333", "#FFFFFF")),
        **_LIGHT),
    ("light", "distinct"): Theme(
        "light", "distinct", bars="#0056AC",
        series=("#0056AC", "#EC5000", "#2B8156", "#7777ED", "#2B0000"), marker="#562B00", marker_text="#562B00",
        held="#565656",
        protocol=(("modbus", "#0056AC", "#FFFFFF"), ("dnp3", "#2B8156", "#FFFFFF"), ("iec104", "#EC5000", "#000000"),
                  ("goose", "#7777ED", "#000000")),
        queue_fill="#EC5000", hex_fill="#EC5000", hex_text="#000000",
        pulse=(("key", "#2B8156", "#FFFFFF"), ("sampled", "#EC5000", "#000000"), ("discarded", "#818181", "#000000"),
               ("inconclusive", "#565656", "#FFFFFF"), ("lost", "#562B00", "#FFFFFF"), ("bell", "#7777ED", "#000000"),
               ("monitor", "#0056AC", "#FFFFFF"), ("decoy", "#000081", "#FFFFFF"), ("unknown", "#2B0000", "#FFFFFF")),
        **_LIGHT),
    ("dark", "standard"): Theme(
        "dark", "standard", bars="#66B4EC",
        series=("#66B4EC", "#FF7474", "#63C77D", "#BB91E3", "#CB9E88"), marker="#FFBF66", marker_text="#FFBF66",
        held="#ACACAC",
        protocol=(("modbus", "#66B4EC", "#000000"), ("dnp3", "#63C77D", "#000000"), ("iec104", "#FF7474", "#000000"),
                  ("goose", "#BB91E3", "#000000")),
        queue_fill="#FFBF66", hex_fill="#50B5EF", hex_text="#101820",
        pulse=(("key", "#63C77D", "#000000"), ("sampled", "#FFBF66", "#000000"), ("discarded", "#A6A6A6", "#000000"),
               ("inconclusive", "#D5D9DD", "#000000"), ("lost", "#CB9E88", "#000000"), ("bell", "#BB91E3", "#000000"),
               ("monitor", "#66B4EC", "#000000"), ("decoy", "#92B2BE", "#000000"), ("unknown", "#E6E6E6", "#000000")),
        **_DARK),
    ("dark", "distinct"): Theme(
        "dark", "distinct", bars="#81ACFF",
        series=("#81ACFF", "#FFD756", "#56DFA0", "#906090", "#FF2200"), marker="#818156", marker_text="#D3D0A0",
        held="#ACACAC",
        protocol=(("modbus", "#81ACFF", "#000000"), ("dnp3", "#56DFA0", "#000000"), ("iec104", "#FF2200", "#000000"),
                  ("goose", "#906090", "#FFFFFF")),
        queue_fill="#FFD756", hex_fill="#50B5EF", hex_text="#101820",
        pulse=(("key", "#56DFA0", "#000000"), ("sampled", "#FFD756", "#000000"), ("discarded", "#ACACAC", "#000000"),
               ("inconclusive", "#818156", "#000000"), ("lost", "#FF2200", "#000000"), ("bell", "#906090", "#FFFFFF"),
               ("monitor", "#81ACFF", "#000000"), ("decoy", "#5656FF", "#FFFFFF"), ("unknown", "#F0F0F0", "#000000")),
        **_DARK),
}

DEFAULT = THEMES[("light", "standard")]


def theme_for(appearance: str, colors: str) -> Theme:
    """The theme for a pair of choices; anything unknown falls back to Light / Standard."""
    return THEMES.get((appearance, colors), DEFAULT)


__all__ = ["APPEARANCES", "COLOR_SETS", "COLOR_SET_LABELS", "APPEARANCE_LABELS", "PROTOCOLS", "PULSE_KINDS",
           "BAND_ALPHA", "Theme", "THEMES", "DEFAULT", "theme_for"]
