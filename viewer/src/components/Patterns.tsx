/** Lithology symbols drawn over the class colour, after the usual mud-log conventions. */
export const PATTERN: Record<string, string> = {
  Sandstone: "dots",
  "Sandstone/Shale": "dots-dashes",
  Shale: "dashes",
  Marl: "dashes-bricks",
  Dolomite: "slanted-bricks",
  Limestone: "bricks",
  Chalk: "bricks",
  Halite: "crosses",
  Anhydrite: "hatch",
  Tuff: "vees",
  Basement: "crosses",
};

const ink = "rgba(20, 24, 33, 0.45)";

export function Patterns() {
  return (
    <defs>
      <pattern id="dots" width="8" height="8" patternUnits="userSpaceOnUse">
        <circle cx="2" cy="2" r="0.9" fill={ink} />
        <circle cx="6" cy="6" r="0.9" fill={ink} />
      </pattern>
      <pattern id="dashes" width="12" height="6" patternUnits="userSpaceOnUse">
        <path d="M1 2h5M7 5h4" stroke={ink} strokeWidth="0.9" />
      </pattern>
      <pattern id="dots-dashes" width="12" height="8" patternUnits="userSpaceOnUse">
        <path d="M1 2h5" stroke={ink} strokeWidth="0.9" />
        <circle cx="9" cy="6" r="0.9" fill={ink} />
      </pattern>
      <pattern id="bricks" width="14" height="8" patternUnits="userSpaceOnUse">
        <path d="M0 0.5h14M0 4.5h14M4 0.5v4M11 4.5v4" stroke={ink} strokeWidth="0.8" fill="none" />
      </pattern>
      <pattern id="slanted-bricks" width="14" height="8" patternUnits="userSpaceOnUse">
        <path d="M0 0.5h14M0 4.5h14M5 0.5l-2 4M12 4.5l-2 4" stroke={ink} strokeWidth="0.8" fill="none" />
      </pattern>
      <pattern id="dashes-bricks" width="14" height="8" patternUnits="userSpaceOnUse">
        <path d="M0 4.5h14M7 4.5v4M2 2h4" stroke={ink} strokeWidth="0.8" fill="none" />
      </pattern>
      <pattern id="crosses" width="10" height="10" patternUnits="userSpaceOnUse">
        <path d="M3 1v4M1 3h4M8 6v4M6 8h4" stroke={ink} strokeWidth="0.8" />
      </pattern>
      <pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse">
        <path d="M0 6l6-6" stroke={ink} strokeWidth="0.8" />
      </pattern>
      <pattern id="vees" width="10" height="8" patternUnits="userSpaceOnUse">
        <path d="M2 2l2 3 2-3" stroke={ink} strokeWidth="0.8" fill="none" />
      </pattern>
    </defs>
  );
}
