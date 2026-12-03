from __future__ import annotations

import html
import math
from pathlib import Path
from string import Template
from typing import Any

from .forecast_comparison_view import comparison_section, tenor_comparison_tables
from .model_editions import edition_identity
from .daily_reflection import PREVIOUS_CLOSE_SPEC, _member_threshold, h5_review_lines, previous_close_window_text


PROBABILITY_LABELS = ("看空", "看多", "震荡")


# Official Tailwind 3.4.17 output for the reference utilities and signal-state variants.
_TAILWIND_CSS = r"""*, ::before, ::after{--tw-border-spacing-x:0;--tw-border-spacing-y:0;--tw-translate-x:0;--tw-translate-y:0;--tw-rotate:0;--tw-skew-x:0;--tw-skew-y:0;--tw-scale-x:1;--tw-scale-y:1;--tw-pan-x: ;--tw-pan-y: ;--tw-pinch-zoom: ;--tw-scroll-snap-strictness:proximity;--tw-gradient-from-position: ;--tw-gradient-via-position: ;--tw-gradient-to-position: ;--tw-ordinal: ;--tw-slashed-zero: ;--tw-numeric-figure: ;--tw-numeric-spacing: ;--tw-numeric-fraction: ;--tw-ring-inset: ;--tw-ring-offset-width:0px;--tw-ring-offset-color:#fff;--tw-ring-color:rgb(59 130 246 / 0.5);--tw-ring-offset-shadow:0 0 #0000;--tw-ring-shadow:0 0 #0000;--tw-shadow:0 0 #0000;--tw-shadow-colored:0 0 #0000;--tw-blur: ;--tw-brightness: ;--tw-contrast: ;--tw-grayscale: ;--tw-hue-rotate: ;--tw-invert: ;--tw-saturate: ;--tw-sepia: ;--tw-drop-shadow: ;--tw-backdrop-blur: ;--tw-backdrop-brightness: ;--tw-backdrop-contrast: ;--tw-backdrop-grayscale: ;--tw-backdrop-hue-rotate: ;--tw-backdrop-invert: ;--tw-backdrop-opacity: ;--tw-backdrop-saturate: ;--tw-backdrop-sepia: ;--tw-contain-size: ;--tw-contain-layout: ;--tw-contain-paint: ;--tw-contain-style: }::backdrop{--tw-border-spacing-x:0;--tw-border-spacing-y:0;--tw-translate-x:0;--tw-translate-y:0;--tw-rotate:0;--tw-skew-x:0;--tw-skew-y:0;--tw-scale-x:1;--tw-scale-y:1;--tw-pan-x: ;--tw-pan-y: ;--tw-pinch-zoom: ;--tw-scroll-snap-strictness:proximity;--tw-gradient-from-position: ;--tw-gradient-via-position: ;--tw-gradient-to-position: ;--tw-ordinal: ;--tw-slashed-zero: ;--tw-numeric-figure: ;--tw-numeric-spacing: ;--tw-numeric-fraction: ;--tw-ring-inset: ;--tw-ring-offset-width:0px;--tw-ring-offset-color:#fff;--tw-ring-color:rgb(59 130 246 / 0.5);--tw-ring-offset-shadow:0 0 #0000;--tw-ring-shadow:0 0 #0000;--tw-shadow:0 0 #0000;--tw-shadow-colored:0 0 #0000;--tw-blur: ;--tw-brightness: ;--tw-contrast: ;--tw-grayscale: ;--tw-hue-rotate: ;--tw-invert: ;--tw-saturate: ;--tw-sepia: ;--tw-drop-shadow: ;--tw-backdrop-blur: ;--tw-backdrop-brightness: ;--tw-backdrop-contrast: ;--tw-backdrop-grayscale: ;--tw-backdrop-hue-rotate: ;--tw-backdrop-invert: ;--tw-backdrop-opacity: ;--tw-backdrop-saturate: ;--tw-backdrop-sepia: ;--tw-contain-size: ;--tw-contain-layout: ;--tw-contain-paint: ;--tw-contain-style: }/* ! tailwindcss v3.4.17 | MIT License | https://tailwindcss.com */*,::after,::before{box-sizing:border-box;border-width:0;border-style:solid;border-color:#e5e7eb}::after,::before{--tw-content:''}:host,html{line-height:1.5;-webkit-text-size-adjust:100%;-moz-tab-size:4;tab-size:4;font-family:ui-sans-serif, system-ui, sans-serif, "Apple Color Emoji", "Segoe UI Emoji", "Segoe UI Symbol", "Noto Color Emoji";font-feature-settings:normal;font-variation-settings:normal;-webkit-tap-highlight-color:transparent}body{margin:0;line-height:inherit}hr{height:0;color:inherit;border-top-width:1px}abbr:where([title]){-webkit-text-decoration:underline dotted;text-decoration:underline dotted}h1,h2,h3,h4,h5,h6{font-size:inherit;font-weight:inherit}a{color:inherit;text-decoration:inherit}b,strong{font-weight:bolder}code,kbd,pre,samp{font-family:ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;font-feature-settings:normal;font-variation-settings:normal;font-size:1em}small{font-size:80%}sub,sup{font-size:75%;line-height:0;position:relative;vertical-align:baseline}sub{bottom:-.25em}sup{top:-.5em}table{text-indent:0;border-color:inherit;border-collapse:collapse}button,input,optgroup,select,textarea{font-family:inherit;font-feature-settings:inherit;font-variation-settings:inherit;font-size:100%;font-weight:inherit;line-height:inherit;letter-spacing:inherit;color:inherit;margin:0;padding:0}button,select{text-transform:none}button,input:where([type=button]),input:where([type=reset]),input:where([type=submit]){-webkit-appearance:button;background-color:transparent;background-image:none}:-moz-focusring{outline:auto}:-moz-ui-invalid{box-shadow:none}progress{vertical-align:baseline}::-webkit-inner-spin-button,::-webkit-outer-spin-button{height:auto}[type=search]{-webkit-appearance:textfield;outline-offset:-2px}::-webkit-search-decoration{-webkit-appearance:none}::-webkit-file-upload-button{-webkit-appearance:button;font:inherit}summary{display:list-item}blockquote,dd,dl,figure,h1,h2,h3,h4,h5,h6,hr,p,pre{margin:0}fieldset{margin:0;padding:0}legend{padding:0}menu,ol,ul{list-style:none;margin:0;padding:0}dialog{padding:0}textarea{resize:vertical}input::placeholder,textarea::placeholder{opacity:1;color:#9ca3af}[role=button],button{cursor:pointer}:disabled{cursor:default}audio,canvas,embed,iframe,img,object,svg,video{display:block;vertical-align:middle}img,video{max-width:100%;height:auto}[hidden]:where(:not([hidden=until-found])){display:none}.fixed{position:fixed}.right-5{right:1.25rem}.top-4{top:1rem}.z-40{z-index:40}.m-0{margin:0px}.mx-1\.5{margin-left:0.375rem;margin-right:0.375rem}.mx-2{margin-left:0.5rem;margin-right:0.5rem}.mx-auto{margin-left:auto;margin-right:auto}.my-\[16px\]{margin-top:16px;margin-bottom:16px}.mb-1{margin-bottom:0.25rem}.mb-3{margin-bottom:0.75rem}.mb-\[11px\]{margin-bottom:11px}.mb-\[12px\]{margin-bottom:12px}.ml-1\.5{margin-left:0.375rem}.mt-0\.5{margin-top:0.125rem}.mt-1{margin-top:0.25rem}.mt-2{margin-top:0.5rem}.mt-2\.5{margin-top:0.625rem}.mt-\[12px\]{margin-top:12px}.mt-\[16px\]{margin-top:16px}.mt-\[20px\]{margin-top:20px}.mt-\[24px\]{margin-top:24px}.mt-\[28px\]{margin-top:28px}.mt-\[30px\]{margin-top:30px}.block{display:block}.flex{display:flex}.inline-flex{display:inline-flex}.grid{display:grid}.hidden{display:none}.h-0{height:0px}.h-1\.5{height:0.375rem}.h-2{height:0.5rem}.h-\[2px\]{height:2px}.h-\[6px\]{height:6px}.h-auto{height:auto}.w-1\.5{width:0.375rem}.w-2{width:0.5rem}.w-2\.5{width:0.625rem}.w-3{width:0.75rem}.w-\[74px\]{width:74px}.w-full{width:100%}.min-w-\[540px\]{min-width:540px}.min-w-\[680px\]{min-width:680px}.min-w-\[700px\]{min-width:700px}.shrink-0{flex-shrink:0}.cursor-pointer{cursor:pointer}.grid-cols-1{grid-template-columns:repeat(1, minmax(0, 1fr))}.grid-cols-2{grid-template-columns:repeat(2, minmax(0, 1fr))}.grid-cols-3{grid-template-columns:repeat(3, minmax(0, 1fr))}.flex-col{flex-direction:column}.flex-wrap{flex-wrap:wrap}.items-end{align-items:flex-end}.items-center{align-items:center}.items-baseline{align-items:baseline}.justify-end{justify-content:flex-end}.justify-center{justify-content:center}.justify-between{justify-content:space-between}.gap-1{gap:0.25rem}.gap-1\.5{gap:0.375rem}.gap-2{gap:0.5rem}.gap-2\.5{gap:0.625rem}.gap-3{gap:0.75rem}.gap-5{gap:1.25rem}.gap-6{gap:1.5rem}.gap-\[1\.5px\]{gap:1.5px}.gap-\[14px\]{gap:14px}.gap-\[16px\]{gap:16px}.space-y-1\.5 > :not([hidden]) ~ :not([hidden]){--tw-space-y-reverse:0;margin-top:calc(0.375rem * calc(1 - var(--tw-space-y-reverse)));margin-bottom:calc(0.375rem * var(--tw-space-y-reverse))}.space-y-7 > :not([hidden]) ~ :not([hidden]){--tw-space-y-reverse:0;margin-top:calc(1.75rem * calc(1 - var(--tw-space-y-reverse)));margin-bottom:calc(1.75rem * var(--tw-space-y-reverse))}.divide-y > :not([hidden]) ~ :not([hidden]){--tw-divide-y-reverse:0;border-top-width:calc(1px * calc(1 - var(--tw-divide-y-reverse)));border-bottom-width:calc(1px * var(--tw-divide-y-reverse))}.divide-\[\#E7E5E0\] > :not([hidden]) ~ :not([hidden]){--tw-divide-opacity:1;border-color:rgb(231 229 224 / var(--tw-divide-opacity, 1))}.overflow-hidden{overflow:hidden}.overflow-x-auto{overflow-x:auto}.whitespace-nowrap{white-space:nowrap}.rounded{border-radius:0.25rem}.rounded-\[1px\]{border-radius:1px}.rounded-\[6px\]{border-radius:6px}.rounded-full{border-radius:9999px}.rounded-md{border-radius:0.375rem}.border{border-width:1px}.border-b{border-bottom-width:1px}.border-l-\[3px\]{border-left-width:3px}.border-l-\[4px\]{border-left-width:4px}.border-t{border-top-width:1px}.border-t-\[3px\]{border-top-width:3px}.border-dashed{border-style:dashed}.border-\[\#147A53\]{--tw-border-opacity:1;border-color:rgb(20 122 83 / var(--tw-border-opacity, 1))}.border-\[\#A7F3D0\]{--tw-border-opacity:1;border-color:rgb(167 243 208 / var(--tw-border-opacity, 1))}.border-\[\#A8A29E\]{--tw-border-opacity:1;border-color:rgb(168 162 158 / var(--tw-border-opacity, 1))}.border-\[\#D6D3CC\]{--tw-border-opacity:1;border-color:rgb(214 211 204 / var(--tw-border-opacity, 1))}.border-\[\#E4E0D8\]{--tw-border-opacity:1;border-color:rgb(228 224 216 / var(--tw-border-opacity, 1))}.border-\[\#E7E5E0\]{--tw-border-opacity:1;border-color:rgb(231 229 224 / var(--tw-border-opacity, 1))}.border-\[\#E8D6B3\]{--tw-border-opacity:1;border-color:rgb(232 214 179 / var(--tw-border-opacity, 1))}.border-\[\#F0EDE7\]{--tw-border-opacity:1;border-color:rgb(240 237 231 / var(--tw-border-opacity, 1))}.border-\[\#147a53\]{--tw-border-opacity:1;border-color:rgb(20 122 83 / var(--tw-border-opacity, 1))}.border-\[\#16855A\]{--tw-border-opacity:1;border-color:rgb(22 133 90 / var(--tw-border-opacity, 1))}.border-\[\#16855a\]{--tw-border-opacity:1;border-color:rgb(22 133 90 / var(--tw-border-opacity, 1))}.border-\[\#1C1917\]{--tw-border-opacity:1;border-color:rgb(28 25 23 / var(--tw-border-opacity, 1))}.border-\[\#1c1917\]{--tw-border-opacity:1;border-color:rgb(28 25 23 / var(--tw-border-opacity, 1))}.border-\[\#332E2A\]{--tw-border-opacity:1;border-color:rgb(51 46 42 / var(--tw-border-opacity, 1))}.border-\[\#332e2a\]{--tw-border-opacity:1;border-color:rgb(51 46 42 / var(--tw-border-opacity, 1))}.border-\[\#44403C\]{--tw-border-opacity:1;border-color:rgb(68 64 60 / var(--tw-border-opacity, 1))}.border-\[\#44403c\]{--tw-border-opacity:1;border-color:rgb(68 64 60 / var(--tw-border-opacity, 1))}.border-\[\#57534E\]{--tw-border-opacity:1;border-color:rgb(87 83 78 / var(--tw-border-opacity, 1))}.border-\[\#57534e\]{--tw-border-opacity:1;border-color:rgb(87 83 78 / var(--tw-border-opacity, 1))}.border-\[\#78716C\]{--tw-border-opacity:1;border-color:rgb(120 113 108 / var(--tw-border-opacity, 1))}.border-\[\#78716c\]{--tw-border-opacity:1;border-color:rgb(120 113 108 / var(--tw-border-opacity, 1))}.border-\[\#925E18\]{--tw-border-opacity:1;border-color:rgb(146 94 24 / var(--tw-border-opacity, 1))}.border-\[\#925e18\]{--tw-border-opacity:1;border-color:rgb(146 94 24 / var(--tw-border-opacity, 1))}.border-\[\#9A5B13\]{--tw-border-opacity:1;border-color:rgb(154 91 19 / var(--tw-border-opacity, 1))}.border-\[\#9A6B38\]{--tw-border-opacity:1;border-color:rgb(154 107 56 / var(--tw-border-opacity, 1))}.border-\[\#9a5b13\]{--tw-border-opacity:1;border-color:rgb(154 91 19 / var(--tw-border-opacity, 1))}.border-\[\#9a6b38\]{--tw-border-opacity:1;border-color:rgb(154 107 56 / var(--tw-border-opacity, 1))}.border-\[\#B45309\]{--tw-border-opacity:1;border-color:rgb(180 83 9 / var(--tw-border-opacity, 1))}.border-\[\#B91C1C\]{--tw-border-opacity:1;border-color:rgb(185 28 28 / var(--tw-border-opacity, 1))}.border-\[\#C27803\]{--tw-border-opacity:1;border-color:rgb(194 120 3 / var(--tw-border-opacity, 1))}.border-\[\#C83232\]{--tw-border-opacity:1;border-color:rgb(200 50 50 / var(--tw-border-opacity, 1))}.border-\[\#D6D3D1\]{--tw-border-opacity:1;border-color:rgb(214 211 209 / var(--tw-border-opacity, 1))}.border-\[\#ECFDF5\]{--tw-border-opacity:1;border-color:rgb(236 253 245 / var(--tw-border-opacity, 1))}.border-\[\#FAF8F5\]{--tw-border-opacity:1;border-color:rgb(250 248 245 / var(--tw-border-opacity, 1))}.border-\[\#FBF6EC\]{--tw-border-opacity:1;border-color:rgb(251 246 236 / var(--tw-border-opacity, 1))}.border-\[\#FECACA\]{--tw-border-opacity:1;border-color:rgb(254 202 202 / var(--tw-border-opacity, 1))}.border-\[\#FEF2F2\]{--tw-border-opacity:1;border-color:rgb(254 242 242 / var(--tw-border-opacity, 1))}.border-\[\#a7f3d0\]{--tw-border-opacity:1;border-color:rgb(167 243 208 / var(--tw-border-opacity, 1))}.border-\[\#a8a29e\]{--tw-border-opacity:1;border-color:rgb(168 162 158 / var(--tw-border-opacity, 1))}.border-\[\#b45309\]{--tw-border-opacity:1;border-color:rgb(180 83 9 / var(--tw-border-opacity, 1))}.border-\[\#b91c1c\]{--tw-border-opacity:1;border-color:rgb(185 28 28 / var(--tw-border-opacity, 1))}.border-\[\#c27803\]{--tw-border-opacity:1;border-color:rgb(194 120 3 / var(--tw-border-opacity, 1))}.border-\[\#c83232\]{--tw-border-opacity:1;border-color:rgb(200 50 50 / var(--tw-border-opacity, 1))}.border-\[\#d6d3cc\]{--tw-border-opacity:1;border-color:rgb(214 211 204 / var(--tw-border-opacity, 1))}.border-\[\#d6d3d1\]{--tw-border-opacity:1;border-color:rgb(214 211 209 / var(--tw-border-opacity, 1))}.border-\[\#e4e0d8\]{--tw-border-opacity:1;border-color:rgb(228 224 216 / var(--tw-border-opacity, 1))}.border-\[\#e7e5e0\]{--tw-border-opacity:1;border-color:rgb(231 229 224 / var(--tw-border-opacity, 1))}.border-\[\#e8d6b3\]{--tw-border-opacity:1;border-color:rgb(232 214 179 / var(--tw-border-opacity, 1))}.border-\[\#ecfdf5\]{--tw-border-opacity:1;border-color:rgb(236 253 245 / var(--tw-border-opacity, 1))}.border-\[\#f0ede7\]{--tw-border-opacity:1;border-color:rgb(240 237 231 / var(--tw-border-opacity, 1))}.border-\[\#faf8f5\]{--tw-border-opacity:1;border-color:rgb(250 248 245 / var(--tw-border-opacity, 1))}.border-\[\#fbf6ec\]{--tw-border-opacity:1;border-color:rgb(251 246 236 / var(--tw-border-opacity, 1))}.border-\[\#fecaca\]{--tw-border-opacity:1;border-color:rgb(254 202 202 / var(--tw-border-opacity, 1))}.border-\[\#fef2f2\]{--tw-border-opacity:1;border-color:rgb(254 242 242 / var(--tw-border-opacity, 1))}.border-l-\[\#9A6B38\]{--tw-border-opacity:1;border-left-color:rgb(154 107 56 / var(--tw-border-opacity, 1))}.border-l-\[\#B45309\]{--tw-border-opacity:1;border-left-color:rgb(180 83 9 / var(--tw-border-opacity, 1))}.border-t-\[\#147A53\]{--tw-border-opacity:1;border-top-color:rgb(20 122 83 / var(--tw-border-opacity, 1))}.border-t-\[\#D6D3CC\]{--tw-border-opacity:1;border-top-color:rgb(214 211 204 / var(--tw-border-opacity, 1))}.border-l-\[\#147A53\]{--tw-border-opacity:1;border-left-color:rgb(20 122 83 / var(--tw-border-opacity, 1))}.border-l-\[\#147a53\]{--tw-border-opacity:1;border-left-color:rgb(20 122 83 / var(--tw-border-opacity, 1))}.border-l-\[\#16855A\]{--tw-border-opacity:1;border-left-color:rgb(22 133 90 / var(--tw-border-opacity, 1))}.border-l-\[\#16855a\]{--tw-border-opacity:1;border-left-color:rgb(22 133 90 / var(--tw-border-opacity, 1))}.border-l-\[\#1C1917\]{--tw-border-opacity:1;border-left-color:rgb(28 25 23 / var(--tw-border-opacity, 1))}.border-l-\[\#1c1917\]{--tw-border-opacity:1;border-left-color:rgb(28 25 23 / var(--tw-border-opacity, 1))}.border-l-\[\#332E2A\]{--tw-border-opacity:1;border-left-color:rgb(51 46 42 / var(--tw-border-opacity, 1))}.border-l-\[\#332e2a\]{--tw-border-opacity:1;border-left-color:rgb(51 46 42 / var(--tw-border-opacity, 1))}.border-l-\[\#44403C\]{--tw-border-opacity:1;border-left-color:rgb(68 64 60 / var(--tw-border-opacity, 1))}.border-l-\[\#44403c\]{--tw-border-opacity:1;border-left-color:rgb(68 64 60 / var(--tw-border-opacity, 1))}.border-l-\[\#57534E\]{--tw-border-opacity:1;border-left-color:rgb(87 83 78 / var(--tw-border-opacity, 1))}.border-l-\[\#57534e\]{--tw-border-opacity:1;border-left-color:rgb(87 83 78 / var(--tw-border-opacity, 1))}.border-l-\[\#78716C\]{--tw-border-opacity:1;border-left-color:rgb(120 113 108 / var(--tw-border-opacity, 1))}.border-l-\[\#78716c\]{--tw-border-opacity:1;border-left-color:rgb(120 113 108 / var(--tw-border-opacity, 1))}.border-l-\[\#925E18\]{--tw-border-opacity:1;border-left-color:rgb(146 94 24 / var(--tw-border-opacity, 1))}.border-l-\[\#925e18\]{--tw-border-opacity:1;border-left-color:rgb(146 94 24 / var(--tw-border-opacity, 1))}.border-l-\[\#9A5B13\]{--tw-border-opacity:1;border-left-color:rgb(154 91 19 / var(--tw-border-opacity, 1))}.border-l-\[\#9a5b13\]{--tw-border-opacity:1;border-left-color:rgb(154 91 19 / var(--tw-border-opacity, 1))}.border-l-\[\#9a6b38\]{--tw-border-opacity:1;border-left-color:rgb(154 107 56 / var(--tw-border-opacity, 1))}.border-l-\[\#A7F3D0\]{--tw-border-opacity:1;border-left-color:rgb(167 243 208 / var(--tw-border-opacity, 1))}.border-l-\[\#A8A29E\]{--tw-border-opacity:1;border-left-color:rgb(168 162 158 / var(--tw-border-opacity, 1))}.border-l-\[\#B91C1C\]{--tw-border-opacity:1;border-left-color:rgb(185 28 28 / var(--tw-border-opacity, 1))}.border-l-\[\#C27803\]{--tw-border-opacity:1;border-left-color:rgb(194 120 3 / var(--tw-border-opacity, 1))}.border-l-\[\#C83232\]{--tw-border-opacity:1;border-left-color:rgb(200 50 50 / var(--tw-border-opacity, 1))}.border-l-\[\#D6D3CC\]{--tw-border-opacity:1;border-left-color:rgb(214 211 204 / var(--tw-border-opacity, 1))}.border-l-\[\#D6D3D1\]{--tw-border-opacity:1;border-left-color:rgb(214 211 209 / var(--tw-border-opacity, 1))}.border-l-\[\#E4E0D8\]{--tw-border-opacity:1;border-left-color:rgb(228 224 216 / var(--tw-border-opacity, 1))}.border-l-\[\#E7E5E0\]{--tw-border-opacity:1;border-left-color:rgb(231 229 224 / var(--tw-border-opacity, 1))}.border-l-\[\#E8D6B3\]{--tw-border-opacity:1;border-left-color:rgb(232 214 179 / var(--tw-border-opacity, 1))}.border-l-\[\#ECFDF5\]{--tw-border-opacity:1;border-left-color:rgb(236 253 245 / var(--tw-border-opacity, 1))}.border-l-\[\#F0EDE7\]{--tw-border-opacity:1;border-left-color:rgb(240 237 231 / var(--tw-border-opacity, 1))}.border-l-\[\#FAF8F5\]{--tw-border-opacity:1;border-left-color:rgb(250 248 245 / var(--tw-border-opacity, 1))}.border-l-\[\#FBF6EC\]{--tw-border-opacity:1;border-left-color:rgb(251 246 236 / var(--tw-border-opacity, 1))}.border-l-\[\#FECACA\]{--tw-border-opacity:1;border-left-color:rgb(254 202 202 / var(--tw-border-opacity, 1))}.border-l-\[\#FEF2F2\]{--tw-border-opacity:1;border-left-color:rgb(254 242 242 / var(--tw-border-opacity, 1))}.border-l-\[\#a7f3d0\]{--tw-border-opacity:1;border-left-color:rgb(167 243 208 / var(--tw-border-opacity, 1))}.border-l-\[\#a8a29e\]{--tw-border-opacity:1;border-left-color:rgb(168 162 158 / var(--tw-border-opacity, 1))}.border-l-\[\#b45309\]{--tw-border-opacity:1;border-left-color:rgb(180 83 9 / var(--tw-border-opacity, 1))}.border-l-\[\#b91c1c\]{--tw-border-opacity:1;border-left-color:rgb(185 28 28 / var(--tw-border-opacity, 1))}.border-l-\[\#c27803\]{--tw-border-opacity:1;border-left-color:rgb(194 120 3 / var(--tw-border-opacity, 1))}.border-l-\[\#c83232\]{--tw-border-opacity:1;border-left-color:rgb(200 50 50 / var(--tw-border-opacity, 1))}.border-l-\[\#d6d3cc\]{--tw-border-opacity:1;border-left-color:rgb(214 211 204 / var(--tw-border-opacity, 1))}.border-l-\[\#d6d3d1\]{--tw-border-opacity:1;border-left-color:rgb(214 211 209 / var(--tw-border-opacity, 1))}.border-l-\[\#e4e0d8\]{--tw-border-opacity:1;border-left-color:rgb(228 224 216 / var(--tw-border-opacity, 1))}.border-l-\[\#e7e5e0\]{--tw-border-opacity:1;border-left-color:rgb(231 229 224 / var(--tw-border-opacity, 1))}.border-l-\[\#e8d6b3\]{--tw-border-opacity:1;border-left-color:rgb(232 214 179 / var(--tw-border-opacity, 1))}.border-l-\[\#ecfdf5\]{--tw-border-opacity:1;border-left-color:rgb(236 253 245 / var(--tw-border-opacity, 1))}.border-l-\[\#f0ede7\]{--tw-border-opacity:1;border-left-color:rgb(240 237 231 / var(--tw-border-opacity, 1))}.border-l-\[\#faf8f5\]{--tw-border-opacity:1;border-left-color:rgb(250 248 245 / var(--tw-border-opacity, 1))}.border-l-\[\#fbf6ec\]{--tw-border-opacity:1;border-left-color:rgb(251 246 236 / var(--tw-border-opacity, 1))}.border-l-\[\#fecaca\]{--tw-border-opacity:1;border-left-color:rgb(254 202 202 / var(--tw-border-opacity, 1))}.border-l-\[\#fef2f2\]{--tw-border-opacity:1;border-left-color:rgb(254 242 242 / var(--tw-border-opacity, 1))}.border-t-\[\#147a53\]{--tw-border-opacity:1;border-top-color:rgb(20 122 83 / var(--tw-border-opacity, 1))}.border-t-\[\#16855A\]{--tw-border-opacity:1;border-top-color:rgb(22 133 90 / var(--tw-border-opacity, 1))}.border-t-\[\#16855a\]{--tw-border-opacity:1;border-top-color:rgb(22 133 90 / var(--tw-border-opacity, 1))}.border-t-\[\#1C1917\]{--tw-border-opacity:1;border-top-color:rgb(28 25 23 / var(--tw-border-opacity, 1))}.border-t-\[\#1c1917\]{--tw-border-opacity:1;border-top-color:rgb(28 25 23 / var(--tw-border-opacity, 1))}.border-t-\[\#332E2A\]{--tw-border-opacity:1;border-top-color:rgb(51 46 42 / var(--tw-border-opacity, 1))}.border-t-\[\#332e2a\]{--tw-border-opacity:1;border-top-color:rgb(51 46 42 / var(--tw-border-opacity, 1))}.border-t-\[\#44403C\]{--tw-border-opacity:1;border-top-color:rgb(68 64 60 / var(--tw-border-opacity, 1))}.border-t-\[\#44403c\]{--tw-border-opacity:1;border-top-color:rgb(68 64 60 / var(--tw-border-opacity, 1))}.border-t-\[\#57534E\]{--tw-border-opacity:1;border-top-color:rgb(87 83 78 / var(--tw-border-opacity, 1))}.border-t-\[\#57534e\]{--tw-border-opacity:1;border-top-color:rgb(87 83 78 / var(--tw-border-opacity, 1))}.border-t-\[\#78716C\]{--tw-border-opacity:1;border-top-color:rgb(120 113 108 / var(--tw-border-opacity, 1))}.border-t-\[\#78716c\]{--tw-border-opacity:1;border-top-color:rgb(120 113 108 / var(--tw-border-opacity, 1))}.border-t-\[\#925E18\]{--tw-border-opacity:1;border-top-color:rgb(146 94 24 / var(--tw-border-opacity, 1))}.border-t-\[\#925e18\]{--tw-border-opacity:1;border-top-color:rgb(146 94 24 / var(--tw-border-opacity, 1))}.border-t-\[\#9A5B13\]{--tw-border-opacity:1;border-top-color:rgb(154 91 19 / var(--tw-border-opacity, 1))}.border-t-\[\#9A6B38\]{--tw-border-opacity:1;border-top-color:rgb(154 107 56 / var(--tw-border-opacity, 1))}.border-t-\[\#9a5b13\]{--tw-border-opacity:1;border-top-color:rgb(154 91 19 / var(--tw-border-opacity, 1))}.border-t-\[\#9a6b38\]{--tw-border-opacity:1;border-top-color:rgb(154 107 56 / var(--tw-border-opacity, 1))}.border-t-\[\#A7F3D0\]{--tw-border-opacity:1;border-top-color:rgb(167 243 208 / var(--tw-border-opacity, 1))}.border-t-\[\#A8A29E\]{--tw-border-opacity:1;border-top-color:rgb(168 162 158 / var(--tw-border-opacity, 1))}.border-t-\[\#B45309\]{--tw-border-opacity:1;border-top-color:rgb(180 83 9 / var(--tw-border-opacity, 1))}.border-t-\[\#B91C1C\]{--tw-border-opacity:1;border-top-color:rgb(185 28 28 / var(--tw-border-opacity, 1))}.border-t-\[\#C27803\]{--tw-border-opacity:1;border-top-color:rgb(194 120 3 / var(--tw-border-opacity, 1))}.border-t-\[\#C83232\]{--tw-border-opacity:1;border-top-color:rgb(200 50 50 / var(--tw-border-opacity, 1))}.border-t-\[\#D6D3D1\]{--tw-border-opacity:1;border-top-color:rgb(214 211 209 / var(--tw-border-opacity, 1))}.border-t-\[\#E4E0D8\]{--tw-border-opacity:1;border-top-color:rgb(228 224 216 / var(--tw-border-opacity, 1))}.border-t-\[\#E7E5E0\]{--tw-border-opacity:1;border-top-color:rgb(231 229 224 / var(--tw-border-opacity, 1))}.border-t-\[\#E8D6B3\]{--tw-border-opacity:1;border-top-color:rgb(232 214 179 / var(--tw-border-opacity, 1))}.border-t-\[\#ECFDF5\]{--tw-border-opacity:1;border-top-color:rgb(236 253 245 / var(--tw-border-opacity, 1))}.border-t-\[\#F0EDE7\]{--tw-border-opacity:1;border-top-color:rgb(240 237 231 / var(--tw-border-opacity, 1))}.border-t-\[\#FAF8F5\]{--tw-border-opacity:1;border-top-color:rgb(250 248 245 / var(--tw-border-opacity, 1))}.border-t-\[\#FBF6EC\]{--tw-border-opacity:1;border-top-color:rgb(251 246 236 / var(--tw-border-opacity, 1))}.border-t-\[\#FECACA\]{--tw-border-opacity:1;border-top-color:rgb(254 202 202 / var(--tw-border-opacity, 1))}.border-t-\[\#FEF2F2\]{--tw-border-opacity:1;border-top-color:rgb(254 242 242 / var(--tw-border-opacity, 1))}.border-t-\[\#a7f3d0\]{--tw-border-opacity:1;border-top-color:rgb(167 243 208 / var(--tw-border-opacity, 1))}.border-t-\[\#a8a29e\]{--tw-border-opacity:1;border-top-color:rgb(168 162 158 / var(--tw-border-opacity, 1))}.border-t-\[\#b45309\]{--tw-border-opacity:1;border-top-color:rgb(180 83 9 / var(--tw-border-opacity, 1))}.border-t-\[\#b91c1c\]{--tw-border-opacity:1;border-top-color:rgb(185 28 28 / var(--tw-border-opacity, 1))}.border-t-\[\#c27803\]{--tw-border-opacity:1;border-top-color:rgb(194 120 3 / var(--tw-border-opacity, 1))}.border-t-\[\#c83232\]{--tw-border-opacity:1;border-top-color:rgb(200 50 50 / var(--tw-border-opacity, 1))}.border-t-\[\#d6d3cc\]{--tw-border-opacity:1;border-top-color:rgb(214 211 204 / var(--tw-border-opacity, 1))}.border-t-\[\#d6d3d1\]{--tw-border-opacity:1;border-top-color:rgb(214 211 209 / var(--tw-border-opacity, 1))}.border-t-\[\#e4e0d8\]{--tw-border-opacity:1;border-top-color:rgb(228 224 216 / var(--tw-border-opacity, 1))}.border-t-\[\#e7e5e0\]{--tw-border-opacity:1;border-top-color:rgb(231 229 224 / var(--tw-border-opacity, 1))}.border-t-\[\#e8d6b3\]{--tw-border-opacity:1;border-top-color:rgb(232 214 179 / var(--tw-border-opacity, 1))}.border-t-\[\#ecfdf5\]{--tw-border-opacity:1;border-top-color:rgb(236 253 245 / var(--tw-border-opacity, 1))}.border-t-\[\#f0ede7\]{--tw-border-opacity:1;border-top-color:rgb(240 237 231 / var(--tw-border-opacity, 1))}.border-t-\[\#faf8f5\]{--tw-border-opacity:1;border-top-color:rgb(250 248 245 / var(--tw-border-opacity, 1))}.border-t-\[\#fbf6ec\]{--tw-border-opacity:1;border-top-color:rgb(251 246 236 / var(--tw-border-opacity, 1))}.border-t-\[\#fecaca\]{--tw-border-opacity:1;border-top-color:rgb(254 202 202 / var(--tw-border-opacity, 1))}.border-t-\[\#fef2f2\]{--tw-border-opacity:1;border-top-color:rgb(254 242 242 / var(--tw-border-opacity, 1))}.bg-\[\#16855A\]{--tw-bg-opacity:1;background-color:rgb(22 133 90 / var(--tw-bg-opacity, 1))}.bg-\[\#1C1917\]{--tw-bg-opacity:1;background-color:rgb(28 25 23 / var(--tw-bg-opacity, 1))}.bg-\[\#57534E\]{--tw-bg-opacity:1;background-color:rgb(87 83 78 / var(--tw-bg-opacity, 1))}.bg-\[\#B45309\]{--tw-bg-opacity:1;background-color:rgb(180 83 9 / var(--tw-bg-opacity, 1))}.bg-\[\#C27803\]{--tw-bg-opacity:1;background-color:rgb(194 120 3 / var(--tw-bg-opacity, 1))}.bg-\[\#C83232\]{--tw-bg-opacity:1;background-color:rgb(200 50 50 / var(--tw-bg-opacity, 1))}.bg-\[\#D6D3D1\]{--tw-bg-opacity:1;background-color:rgb(214 211 209 / var(--tw-bg-opacity, 1))}.bg-\[\#ECFDF5\]{--tw-bg-opacity:1;background-color:rgb(236 253 245 / var(--tw-bg-opacity, 1))}.bg-\[\#F0EDE7\]{--tw-bg-opacity:1;background-color:rgb(240 237 231 / var(--tw-bg-opacity, 1))}.bg-\[\#FAF8F5\]{--tw-bg-opacity:1;background-color:rgb(250 248 245 / var(--tw-bg-opacity, 1))}.bg-\[\#FBF6EC\]{--tw-bg-opacity:1;background-color:rgb(251 246 236 / var(--tw-bg-opacity, 1))}.bg-white{--tw-bg-opacity:1;background-color:rgb(255 255 255 / var(--tw-bg-opacity, 1))}.bg-\[\#147A53\]{--tw-bg-opacity:1;background-color:rgb(20 122 83 / var(--tw-bg-opacity, 1))}.bg-\[\#147a53\]{--tw-bg-opacity:1;background-color:rgb(20 122 83 / var(--tw-bg-opacity, 1))}.bg-\[\#16855a\]{--tw-bg-opacity:1;background-color:rgb(22 133 90 / var(--tw-bg-opacity, 1))}.bg-\[\#1c1917\]{--tw-bg-opacity:1;background-color:rgb(28 25 23 / var(--tw-bg-opacity, 1))}.bg-\[\#332E2A\]{--tw-bg-opacity:1;background-color:rgb(51 46 42 / var(--tw-bg-opacity, 1))}.bg-\[\#332e2a\]{--tw-bg-opacity:1;background-color:rgb(51 46 42 / var(--tw-bg-opacity, 1))}.bg-\[\#44403C\]{--tw-bg-opacity:1;background-color:rgb(68 64 60 / var(--tw-bg-opacity, 1))}.bg-\[\#44403c\]{--tw-bg-opacity:1;background-color:rgb(68 64 60 / var(--tw-bg-opacity, 1))}.bg-\[\#57534e\]{--tw-bg-opacity:1;background-color:rgb(87 83 78 / var(--tw-bg-opacity, 1))}.bg-\[\#78716C\]{--tw-bg-opacity:1;background-color:rgb(120 113 108 / var(--tw-bg-opacity, 1))}.bg-\[\#78716c\]{--tw-bg-opacity:1;background-color:rgb(120 113 108 / var(--tw-bg-opacity, 1))}.bg-\[\#925E18\]{--tw-bg-opacity:1;background-color:rgb(146 94 24 / var(--tw-bg-opacity, 1))}.bg-\[\#925e18\]{--tw-bg-opacity:1;background-color:rgb(146 94 24 / var(--tw-bg-opacity, 1))}.bg-\[\#9A5B13\]{--tw-bg-opacity:1;background-color:rgb(154 91 19 / var(--tw-bg-opacity, 1))}.bg-\[\#9A6B38\]{--tw-bg-opacity:1;background-color:rgb(154 107 56 / var(--tw-bg-opacity, 1))}.bg-\[\#9a5b13\]{--tw-bg-opacity:1;background-color:rgb(154 91 19 / var(--tw-bg-opacity, 1))}.bg-\[\#9a6b38\]{--tw-bg-opacity:1;background-color:rgb(154 107 56 / var(--tw-bg-opacity, 1))}.bg-\[\#A7F3D0\]{--tw-bg-opacity:1;background-color:rgb(167 243 208 / var(--tw-bg-opacity, 1))}.bg-\[\#A8A29E\]{--tw-bg-opacity:1;background-color:rgb(168 162 158 / var(--tw-bg-opacity, 1))}.bg-\[\#B91C1C\]{--tw-bg-opacity:1;background-color:rgb(185 28 28 / var(--tw-bg-opacity, 1))}.bg-\[\#D6D3CC\]{--tw-bg-opacity:1;background-color:rgb(214 211 204 / var(--tw-bg-opacity, 1))}.bg-\[\#E4E0D8\]{--tw-bg-opacity:1;background-color:rgb(228 224 216 / var(--tw-bg-opacity, 1))}.bg-\[\#E7E5E0\]{--tw-bg-opacity:1;background-color:rgb(231 229 224 / var(--tw-bg-opacity, 1))}.bg-\[\#E8D6B3\]{--tw-bg-opacity:1;background-color:rgb(232 214 179 / var(--tw-bg-opacity, 1))}.bg-\[\#FECACA\]{--tw-bg-opacity:1;background-color:rgb(254 202 202 / var(--tw-bg-opacity, 1))}.bg-\[\#FEF2F2\]{--tw-bg-opacity:1;background-color:rgb(254 242 242 / var(--tw-bg-opacity, 1))}.bg-\[\#a7f3d0\]{--tw-bg-opacity:1;background-color:rgb(167 243 208 / var(--tw-bg-opacity, 1))}.bg-\[\#a8a29e\]{--tw-bg-opacity:1;background-color:rgb(168 162 158 / var(--tw-bg-opacity, 1))}.bg-\[\#b45309\]{--tw-bg-opacity:1;background-color:rgb(180 83 9 / var(--tw-bg-opacity, 1))}.bg-\[\#b91c1c\]{--tw-bg-opacity:1;background-color:rgb(185 28 28 / var(--tw-bg-opacity, 1))}.bg-\[\#c27803\]{--tw-bg-opacity:1;background-color:rgb(194 120 3 / var(--tw-bg-opacity, 1))}.bg-\[\#c83232\]{--tw-bg-opacity:1;background-color:rgb(200 50 50 / var(--tw-bg-opacity, 1))}.bg-\[\#d6d3cc\]{--tw-bg-opacity:1;background-color:rgb(214 211 204 / var(--tw-bg-opacity, 1))}.bg-\[\#d6d3d1\]{--tw-bg-opacity:1;background-color:rgb(214 211 209 / var(--tw-bg-opacity, 1))}.bg-\[\#e4e0d8\]{--tw-bg-opacity:1;background-color:rgb(228 224 216 / var(--tw-bg-opacity, 1))}.bg-\[\#e7e5e0\]{--tw-bg-opacity:1;background-color:rgb(231 229 224 / var(--tw-bg-opacity, 1))}.bg-\[\#e8d6b3\]{--tw-bg-opacity:1;background-color:rgb(232 214 179 / var(--tw-bg-opacity, 1))}.bg-\[\#ecfdf5\]{--tw-bg-opacity:1;background-color:rgb(236 253 245 / var(--tw-bg-opacity, 1))}.bg-\[\#f0ede7\]{--tw-bg-opacity:1;background-color:rgb(240 237 231 / var(--tw-bg-opacity, 1))}.bg-\[\#faf8f5\]{--tw-bg-opacity:1;background-color:rgb(250 248 245 / var(--tw-bg-opacity, 1))}.bg-\[\#fbf6ec\]{--tw-bg-opacity:1;background-color:rgb(251 246 236 / var(--tw-bg-opacity, 1))}.bg-\[\#fecaca\]{--tw-bg-opacity:1;background-color:rgb(254 202 202 / var(--tw-bg-opacity, 1))}.bg-\[\#fef2f2\]{--tw-bg-opacity:1;background-color:rgb(254 242 242 / var(--tw-bg-opacity, 1))}.px-2{padding-left:0.5rem;padding-right:0.5rem}.px-2\.5{padding-left:0.625rem;padding-right:0.625rem}.px-3{padding-left:0.75rem;padding-right:0.75rem}.px-3\.5{padding-left:0.875rem;padding-right:0.875rem}.px-5{padding-left:1.25rem;padding-right:1.25rem}.px-6{padding-left:1.5rem;padding-right:1.5rem}.px-\[16px\]{padding-left:16px;padding-right:16px}.px-\[18px\]{padding-left:18px;padding-right:18px}.py-0\.5{padding-top:0.125rem;padding-bottom:0.125rem}.py-1{padding-top:0.25rem;padding-bottom:0.25rem}.py-1\.5{padding-top:0.375rem;padding-bottom:0.375rem}.py-2{padding-top:0.5rem;padding-bottom:0.5rem}.py-3\.5{padding-top:0.875rem;padding-bottom:0.875rem}.py-7{padding-top:1.75rem;padding-bottom:1.75rem}.py-\[13px\]{padding-top:13px;padding-bottom:13px}.py-\[14px\]{padding-top:14px;padding-bottom:14px}.py-\[15px\]{padding-top:15px;padding-bottom:15px}.py-\[18px\]{padding-top:18px;padding-bottom:18px}.pb-2{padding-bottom:0.5rem}.pb-8{padding-bottom:2rem}.pb-\[14px\]{padding-bottom:14px}.pt-2{padding-top:0.5rem}.pt-3{padding-top:0.75rem}.pt-4{padding-top:1rem}.pt-\[12px\]{padding-top:12px}.pt-\[9px\]{padding-top:9px}.text-right{text-align:right}.text-\[11\.5px\]{font-size:11.5px}.text-\[11px\]{font-size:11px}.text-\[12\.5px\]{font-size:12.5px}.text-\[12px\]{font-size:12px}.text-\[13px\]{font-size:13px}.text-\[14\.5px\]{font-size:14.5px}.text-\[14px\]{font-size:14px}.text-\[15\.5px\]{font-size:15.5px}.text-\[16px\]{font-size:16px}.text-\[17px\]{font-size:17px}.text-\[22px\]{font-size:22px}.font-bold{font-weight:700}.font-medium{font-weight:500}.font-normal{font-weight:400}.font-semibold{font-weight:600}.leading-relaxed{line-height:1.625}.leading-snug{line-height:1.375}.tracking-\[-0\.01em\]{letter-spacing:-0.01em}.tracking-\[-0\.02em\]{letter-spacing:-0.02em}.tracking-\[0\.04em\]{letter-spacing:0.04em}.tracking-\[0\.06em\]{letter-spacing:0.06em}.text-\[\#147A53\]{--tw-text-opacity:1;color:rgb(20 122 83 / var(--tw-text-opacity, 1))}.text-\[\#1C1917\]{--tw-text-opacity:1;color:rgb(28 25 23 / var(--tw-text-opacity, 1))}.text-\[\#44403C\]{--tw-text-opacity:1;color:rgb(68 64 60 / var(--tw-text-opacity, 1))}.text-\[\#78716C\]{--tw-text-opacity:1;color:rgb(120 113 108 / var(--tw-text-opacity, 1))}.text-\[\#925E18\]{--tw-text-opacity:1;color:rgb(146 94 24 / var(--tw-text-opacity, 1))}.text-\[\#9A5B13\]{--tw-text-opacity:1;color:rgb(154 91 19 / var(--tw-text-opacity, 1))}.text-\[\#9A6B38\]{--tw-text-opacity:1;color:rgb(154 107 56 / var(--tw-text-opacity, 1))}.text-\[\#A8A29E\]{--tw-text-opacity:1;color:rgb(168 162 158 / var(--tw-text-opacity, 1))}.text-\[\#B45309\]{--tw-text-opacity:1;color:rgb(180 83 9 / var(--tw-text-opacity, 1))}.text-\[\#B91C1C\]{--tw-text-opacity:1;color:rgb(185 28 28 / var(--tw-text-opacity, 1))}.text-\[\#D6D3CC\]{--tw-text-opacity:1;color:rgb(214 211 204 / var(--tw-text-opacity, 1))}.text-white{--tw-text-opacity:1;color:rgb(255 255 255 / var(--tw-text-opacity, 1))}.text-\[\#147a53\]{--tw-text-opacity:1;color:rgb(20 122 83 / var(--tw-text-opacity, 1))}.text-\[\#16855A\]{--tw-text-opacity:1;color:rgb(22 133 90 / var(--tw-text-opacity, 1))}.text-\[\#16855a\]{--tw-text-opacity:1;color:rgb(22 133 90 / var(--tw-text-opacity, 1))}.text-\[\#1c1917\]{--tw-text-opacity:1;color:rgb(28 25 23 / var(--tw-text-opacity, 1))}.text-\[\#332E2A\]{--tw-text-opacity:1;color:rgb(51 46 42 / var(--tw-text-opacity, 1))}.text-\[\#332e2a\]{--tw-text-opacity:1;color:rgb(51 46 42 / var(--tw-text-opacity, 1))}.text-\[\#44403c\]{--tw-text-opacity:1;color:rgb(68 64 60 / var(--tw-text-opacity, 1))}.text-\[\#57534E\]{--tw-text-opacity:1;color:rgb(87 83 78 / var(--tw-text-opacity, 1))}.text-\[\#57534e\]{--tw-text-opacity:1;color:rgb(87 83 78 / var(--tw-text-opacity, 1))}.text-\[\#78716c\]{--tw-text-opacity:1;color:rgb(120 113 108 / var(--tw-text-opacity, 1))}.text-\[\#925e18\]{--tw-text-opacity:1;color:rgb(146 94 24 / var(--tw-text-opacity, 1))}.text-\[\#9a5b13\]{--tw-text-opacity:1;color:rgb(154 91 19 / var(--tw-text-opacity, 1))}.text-\[\#9a6b38\]{--tw-text-opacity:1;color:rgb(154 107 56 / var(--tw-text-opacity, 1))}.text-\[\#A7F3D0\]{--tw-text-opacity:1;color:rgb(167 243 208 / var(--tw-text-opacity, 1))}.text-\[\#C27803\]{--tw-text-opacity:1;color:rgb(194 120 3 / var(--tw-text-opacity, 1))}.text-\[\#C83232\]{--tw-text-opacity:1;color:rgb(200 50 50 / var(--tw-text-opacity, 1))}.text-\[\#D6D3D1\]{--tw-text-opacity:1;color:rgb(214 211 209 / var(--tw-text-opacity, 1))}.text-\[\#E4E0D8\]{--tw-text-opacity:1;color:rgb(228 224 216 / var(--tw-text-opacity, 1))}.text-\[\#E7E5E0\]{--tw-text-opacity:1;color:rgb(231 229 224 / var(--tw-text-opacity, 1))}.text-\[\#E8D6B3\]{--tw-text-opacity:1;color:rgb(232 214 179 / var(--tw-text-opacity, 1))}.text-\[\#ECFDF5\]{--tw-text-opacity:1;color:rgb(236 253 245 / var(--tw-text-opacity, 1))}.text-\[\#F0EDE7\]{--tw-text-opacity:1;color:rgb(240 237 231 / var(--tw-text-opacity, 1))}.text-\[\#FAF8F5\]{--tw-text-opacity:1;color:rgb(250 248 245 / var(--tw-text-opacity, 1))}.text-\[\#FBF6EC\]{--tw-text-opacity:1;color:rgb(251 246 236 / var(--tw-text-opacity, 1))}.text-\[\#FECACA\]{--tw-text-opacity:1;color:rgb(254 202 202 / var(--tw-text-opacity, 1))}.text-\[\#FEF2F2\]{--tw-text-opacity:1;color:rgb(254 242 242 / var(--tw-text-opacity, 1))}.text-\[\#a7f3d0\]{--tw-text-opacity:1;color:rgb(167 243 208 / var(--tw-text-opacity, 1))}.text-\[\#a8a29e\]{--tw-text-opacity:1;color:rgb(168 162 158 / var(--tw-text-opacity, 1))}.text-\[\#b45309\]{--tw-text-opacity:1;color:rgb(180 83 9 / var(--tw-text-opacity, 1))}.text-\[\#b91c1c\]{--tw-text-opacity:1;color:rgb(185 28 28 / var(--tw-text-opacity, 1))}.text-\[\#c27803\]{--tw-text-opacity:1;color:rgb(194 120 3 / var(--tw-text-opacity, 1))}.text-\[\#c83232\]{--tw-text-opacity:1;color:rgb(200 50 50 / var(--tw-text-opacity, 1))}.text-\[\#d6d3cc\]{--tw-text-opacity:1;color:rgb(214 211 204 / var(--tw-text-opacity, 1))}.text-\[\#d6d3d1\]{--tw-text-opacity:1;color:rgb(214 211 209 / var(--tw-text-opacity, 1))}.text-\[\#e4e0d8\]{--tw-text-opacity:1;color:rgb(228 224 216 / var(--tw-text-opacity, 1))}.text-\[\#e7e5e0\]{--tw-text-opacity:1;color:rgb(231 229 224 / var(--tw-text-opacity, 1))}.text-\[\#e8d6b3\]{--tw-text-opacity:1;color:rgb(232 214 179 / var(--tw-text-opacity, 1))}.text-\[\#ecfdf5\]{--tw-text-opacity:1;color:rgb(236 253 245 / var(--tw-text-opacity, 1))}.text-\[\#f0ede7\]{--tw-text-opacity:1;color:rgb(240 237 231 / var(--tw-text-opacity, 1))}.text-\[\#faf8f5\]{--tw-text-opacity:1;color:rgb(250 248 245 / var(--tw-text-opacity, 1))}.text-\[\#fbf6ec\]{--tw-text-opacity:1;color:rgb(251 246 236 / var(--tw-text-opacity, 1))}.text-\[\#fecaca\]{--tw-text-opacity:1;color:rgb(254 202 202 / var(--tw-text-opacity, 1))}.text-\[\#fef2f2\]{--tw-text-opacity:1;color:rgb(254 242 242 / var(--tw-text-opacity, 1))}.shadow-md{--tw-shadow:0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);--tw-shadow-colored:0 4px 6px -1px var(--tw-shadow-color), 0 2px 4px -2px var(--tw-shadow-color);box-shadow:var(--tw-ring-offset-shadow, 0 0 #0000), var(--tw-ring-shadow, 0 0 #0000), var(--tw-shadow)}.transition-colors{transition-property:color, background-color, border-color, fill, stroke, -webkit-text-decoration-color;transition-property:color, background-color, border-color, text-decoration-color, fill, stroke;transition-property:color, background-color, border-color, text-decoration-color, fill, stroke, -webkit-text-decoration-color;transition-timing-function:cubic-bezier(0.4, 0, 0.2, 1);transition-duration:150ms}.transition-transform{transition-property:transform;transition-timing-function:cubic-bezier(0.4, 0, 0.2, 1);transition-duration:150ms}.duration-150{transition-duration:150ms}.hover\:bg-\[\#332E2A\]:hover{--tw-bg-opacity:1;background-color:rgb(51 46 42 / var(--tw-bg-opacity, 1))}.hover\:text-\[\#1C1917\]:hover{--tw-text-opacity:1;color:rgb(28 25 23 / var(--tw-text-opacity, 1))}@media (min-width: 640px){.sm\:inline{display:inline}.sm\:grid-cols-2{grid-template-columns:repeat(2, minmax(0, 1fr))}.sm\:grid-cols-3{grid-template-columns:repeat(3, minmax(0, 1fr))}.sm\:divide-x > :not([hidden]) ~ :not([hidden]){--tw-divide-x-reverse:0;border-right-width:calc(1px * var(--tw-divide-x-reverse));border-left-width:calc(1px * calc(1 - var(--tw-divide-x-reverse)))}.sm\:divide-y-0 > :not([hidden]) ~ :not([hidden]){--tw-divide-y-reverse:0;border-top-width:calc(0px * calc(1 - var(--tw-divide-y-reverse)));border-bottom-width:calc(0px * var(--tw-divide-y-reverse))}.sm\:px-10{padding-left:2.5rem;padding-right:2.5rem}.sm\:px-6{padding-left:1.5rem;padding-right:1.5rem}.sm\:py-9{padding-top:2.25rem;padding-bottom:2.25rem}}@media (min-width: 768px){.md\:grid-cols-2{grid-template-columns:repeat(2, minmax(0, 1fr))}.md\:flex-row{flex-direction:row}.md\:items-center{align-items:center}.md\:justify-between{justify-content:space-between}}@media print{.print\:grid-cols-2{grid-template-columns:repeat(2, minmax(0, 1fr))}}"""


# The approved Version A stylesheet is embedded verbatim for offline rendering.
REPORT_CSS = """
    /* 暖调纸面 × 炭黑古铜色板（全站零蓝色） */
    :root {
      --canvas: #f3f1ec;
      --paper: #ffffff;
      --ivory: #faf8f5;
      --ink: #1c1917;
      --ink-2: #44403c;
      --muted: #78716c;
      --subtle: #a8a29e;
      --line: #e7e5e0;
      --line-strong: #d6d3cc;
      --sheet-border: #e4e0d8;
      --bronze: #9a6b38;
      --bull: #b91c1c;
      --bull-bar: #c83232;
      --bear: #147a53;
      --bear-bar: #16855a;
      --range: #78716c;
      --range-bar: #d6d3d1;
      --strict-border: #c27803;
      --strict-ink: #b45309;
      --sand-bg: #fbf6ec;
      --sand-ink: #925e18;
      --sand-border: #e8d6b3;
    }

    * {
      box-sizing: border-box;
    }

    html {
      background: var(--canvas);
      scroll-behavior: smooth;
    }

    body {
      margin: 0;
      background: var(--canvas);
      color: var(--ink);
      font-family: "Inter", -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", "Noto Sans CJK SC", sans-serif;
      font-variant-numeric: tabular-nums;
      -webkit-font-smoothing: antialiased;
      -moz-osx-font-smoothing: grayscale;
    }

    /* 双页纸面容器 */
    .sheet {
      width: min(940px, 100%);
      margin: 0 auto;
      background: var(--paper);
      border: 1px solid var(--sheet-border);
      border-top: 3px solid var(--ink);
      border-radius: 6px;
      padding: 38px 46px 32px;
      box-shadow: 0 12px 32px rgba(28, 25, 23, 0.06);
    }

    .sheet + .sheet {
      margin-top: 28px;
    }

    /* 瑞士三线表 */
    .swiss-table {
      width: 100%;
      border-collapse: collapse;
      border-top: 1.5px solid var(--ink);
      border-bottom: 1px solid var(--line-strong);
      font-size: 12.5px;
    }

    .swiss-table thead th {
      background: var(--ivory);
      color: var(--muted);
      font-size: 11.5px;
      font-weight: 600;
      text-align: left;
      padding: 10px 12px;
      border-bottom: 1px solid var(--line-strong);
      white-space: nowrap;
    }

    .swiss-table tbody th,
    .swiss-table tbody td {
      padding: 12px 12px;
      text-align: left;
      vertical-align: middle;
      color: var(--ink-2);
    }

    .swiss-table tbody tr + tr {
      border-top: 1px solid var(--line);
    }

    .swiss-table tbody th {
      color: var(--ink);
      font-weight: 600;
      white-space: nowrap;
    }

    .swiss-table th.number,
    .swiss-table td.number {
      text-align: right;
      white-space: nowrap;
    }

    .appendix-table thead th {
      padding: 8px 10px;
      font-size: 11px;
    }

    .appendix-table tbody th,
    .appendix-table tbody td {
      padding: 8px 10px;
      font-size: 12px;
    }

    /* SNR 古铜蓄力条与 80% 出手门槛刻度 */
    .snr-meter {
      position: relative;
      display: block;
      width: 108px;
      height: 4px;
      background: var(--line);
      border-radius: 999px;
    }

    .snr-meter-fill {
      display: block;
      height: 100%;
      background: var(--bronze);
      border-radius: 999px;
    }

    .snr-meter-tick {
      position: absolute;
      left: 80%;
      top: -3px;
      bottom: -3px;
      width: 1.5px;
      background: var(--ink);
    }

    /* 散点交互悬停提示 */
    .scatter-hit {
      cursor: pointer;
    }

    .scatter-hit:hover {
      filter: drop-shadow(0 2px 4px rgba(20, 122, 83, 0.25));
    }

    .svg-tooltip {
      position: fixed;
      z-index: 60;
      pointer-events: none;
      background: rgba(28, 25, 23, 0.95);
      color: #ffffff;
      padding: 7px 10px;
      border-radius: 5px;
      font-size: 11.5px;
      line-height: 1.48;
      white-space: nowrap;
      opacity: 0;
      transform: translateY(4px);
      transition: opacity 0.14s ease, transform 0.14s ease;
      font-variant-numeric: tabular-nums;
      box-shadow: 0 6px 18px rgba(28, 25, 23, 0.2);
    }

    .svg-tooltip.is-visible {
      opacity: 1;
      transform: translateY(0);
    }

    /* 折叠审计附录 */
    .audit-appendix > summary {
      list-style: none;
      cursor: pointer;
      user-select: none;
    }

    .audit-appendix > summary::-webkit-details-marker {
      display: none;
    }

    .audit-appendix[open] .appendix-chevron {
      transform: rotate(90deg);
    }

    .divergence-note {
      display: block;
      border-left: 3px solid var(--sand-border);
      background: var(--ivory);
      padding: 8px 12px;
      margin: 0 0 12px;
      font-size: 12px;
      color: var(--ink-2);
      line-height: 1.55;
    }

    .bearish {
      color: var(--bear);
    }

    .bullish {
      color: var(--bull);
    }

    .range {
      color: var(--range);
    }

    /* 移动端适配 */
    @media (max-width: 768px) {
      .sheet {
        padding: 24px 20px 22px;
        border-radius: 4px;
      }
      .sheet + .sheet {
        margin-top: 18px;
      }
    }

    /* A4 精确双页打印规则 */
    @page {
      size: A4 portrait;
      margin: 10mm;
    }

    @media print {
      html,
      body {
        background: #ffffff !important;
        -webkit-print-color-adjust: exact;
        print-color-adjust: exact;
      }

      .canvas-shell {
        padding: 0 !important;
      }

      .screen-only,
      .audit-appendix-wrap,
      .audit-appendix {
        display: none !important;
      }

      .sheet {
        width: 100% !important;
        max-width: none !important;
        margin: 0 !important;
        border: 0 !important;
        border-top: 2.5px solid var(--ink) !important;
        border-radius: 0 !important;
        box-shadow: none !important;
        padding: 12px 0 6px !important;
      }

      .sheet-one {
        page-break-after: always;
        break-after: page;
      }

      .sheet-two {
        margin-top: 0 !important;
        page-break-after: auto;
        break-after: auto;
      }

      .print-avoid {
        break-inside: avoid;
      }

      .table-scroll {
        overflow: visible !important;
      }

      .swiss-table {
        font-size: 9pt;
      }

      .swiss-table thead th {
        padding: 7px 8px;
      }

      .swiss-table tbody th,
      .swiss-table tbody td {
        padding: 8px 8px;
      }
    }
  """


_REPORT_TEMPLATE = Template("""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="creditbond-report-layout" content="two-page">
  <meta name="creditbond-signal-date" content="$issue">
  <title>信用债策略日报｜${issue}｜${edition}</title>

  <style>$report_css</style>
  <style data-tailwind-version="3.4.17">$utilities</style>
  <style>
    @media print { .strict-hero { flex-direction: row; align-items: center; justify-content: space-between; } }
    .forecast-detail, .issued-record table, .issued-comparison table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
    .forecast-detail { margin-top: 6px; font-size: 10.5px; line-height: 1.4; color: var(--ink-2); }
    .forecast-detail caption { color: var(--muted); text-align: left; }
    .forecast-detail th, .forecast-detail td, .issued-record th, .issued-record td { padding: 2px 3px; text-align: right; }
    .forecast-detail th:first-child, .issued-record th:first-child { text-align: left; }
    .forecast-detail thead, .issued-record thead { color: var(--muted); border-bottom: 1px solid var(--sand-border); }
    .issued-record { margin-top: 14px; font-size: 11px; }
    .issued-record caption { text-align: left; color: var(--ink); font-weight: 700; }
    .issued-comparison { width: min(940px, 100%); margin: 20px auto 0; padding: 16px 24px; background: white; font-size: 12px; }
    .issued-comparison h2, .issued-comparison h3 { margin: 8px 0; font-weight: 700; }
    .issued-comparison th, .issued-comparison td { padding: 4px 6px; border-bottom: 1px solid var(--sand-border); }
    .issued-comparison .forecast-scroll { overflow: auto; }
    @media print {
      .issued-comparison { display: none; }
      .sheet-one:has(.forecast-detail) .threshold-chart svg { max-height: 218px; }
      .sheet-one:has(.forecast-detail) .strict-section,
      .sheet-two:has(.issued-record) section[aria-labelledby="driver-curve-heading"] { margin-top: 16px; }
      .sheet-one:has(.forecast-detail) .term-card { padding: 8px 11px; }
      .sheet:has(.forecast-detail, .issued-record) footer { margin-top: 10px; padding-top: 6px; }
      .sheet-two:has(.issued-record) .drivers-grid > div { padding: 9px 12px; }
      .sheet-two:has(.issued-record) .drivers-grid { gap: 10px; }
      .sheet-two:has(.issued-record) .swiss-table tbody :is(td, th) { padding: 5px 7px; }
    }
    .audit-review :is(h3, p) { margin-top: 10px; margin-bottom: 6px; }
  </style>
</head>
<body>

  <div class="screen-only fixed top-4 right-5 z-40">
    <button
      id="printBtn"
      type="button"
      class="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-md bg-[#1C1917] text-white text-[12px] font-medium shadow-md hover:bg-[#332E2A] transition-colors cursor-pointer"
    >
      <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
        <polyline points="6 9 6 2 18 2 18 9"></polyline>
        <path d="M6 18H4a2 2 0 0 1-2-2v-5a2 2 0 0 1 2-2h16a2 2 0 0 1 2 2v5a2 2 0 0 1-2 2h-2"></path>
        <rect x="6" y="14" width="12" height="8"></rect>
      </svg>
      <span>打印 / 导出 2 页 PDF</span>
    </button>
  </div>

  <div class="canvas-shell px-3 sm:px-6 py-7 sm:py-9">

    <article class="sheet sheet-one" aria-label="第一页：主模型严格方向信号">

      <header class="flex flex-wrap items-baseline justify-between gap-3 pb-[14px] border-b border-[#E7E5E0]">
        <div class="flex items-center gap-2.5">
          <span class="text-[16px] font-bold text-[#1C1917] tracking-[-0.02em]">信用债策略日报</span>
          <span class="px-2 py-0.5 rounded bg-[#FAF8F5] border border-[#E7E5E0] text-[11px] font-medium text-[#78716C]">${edition}</span>
        </div>
        <div class="text-[12px] text-[#78716C]">
          发报 <strong class="font-semibold text-[#1C1917]">${issue}</strong>
          <span class="mx-1.5 text-[#D6D3CC]">·</span>估值 ${valuation_short}
          <span class="mx-1.5 text-[#D6D3CC]">·</span>到期 ${end_short}
        </div>
      </header>

      ${strict_sections}

      <footer class="mt-[28px] pt-[12px] border-t border-[#E7E5E0] flex items-center justify-between text-[11px] text-[#A8A29E]">
        <span>信用债 AI 研究框架 · ${edition}</span>
        <span class="font-medium tracking-[0.04em]">01 / 02</span>
      </footer>
    </article>

    <article class="sheet sheet-two" aria-label="第二页：精选旁路信号、走势与治理">
      ${shadow_section}

      <section class="mt-[30px] print-avoid" aria-labelledby="driver-curve-heading">
        <div class="flex items-baseline justify-between gap-3 mb-[12px]">
          <div class="flex items-baseline gap-2.5">
            <span class="text-[12px] font-bold text-[#9A6B38] tracking-[0.06em]">03</span>
            <h2 id="driver-curve-heading" class="text-[15.5px] font-bold text-[#1C1917] tracking-[-0.01em]">驱动拆解与曲线形态</h2>
          </div>
          <span class="text-[11.5px] text-[#78716C]">近 20 日 · bp</span>
        </div>

        <div class="bento-4 drivers-grid grid grid-cols-1 md:grid-cols-2 print:grid-cols-2 gap-[16px]">

          <div class="bg-[#FAF8F5] border border-[#E7E5E0] rounded-[6px] px-[18px] py-[15px] flex flex-col justify-between">
            <div class="flex flex-wrap items-center justify-between gap-2 pb-2 border-b border-[#E7E5E0]">
              <h3 class="text-[13px] font-bold text-[#1C1917]">20日变动拆解</h3>
              <div class="flex items-center gap-2.5 text-[11px] text-[#78716C]">
                <span class="inline-flex items-center gap-1">
                  <i class="w-2.5 h-2 rounded-[1px] bg-[#57534E]"></i>国债端
                </span>
                <span class="inline-flex items-center gap-1">
                  <i class="w-2.5 h-2 rounded-[1px] bg-[#C27803]"></i>信用利差
                </span>
                <span class="inline-flex items-center gap-1">
                  <i class="w-2 h-2 rounded-full bg-[#1C1917]"></i>净变动
                </span>
              </div>
            </div>

            <div class="mt-2.5 w-full">
              $driver_chart
            </div>
          </div>

          <div class="bg-[#FAF8F5] border border-[#E7E5E0] rounded-[6px] px-[18px] py-[15px] flex flex-col justify-between">
            <div>
              <div class="flex items-center justify-between gap-2 pb-2 border-b border-[#E7E5E0]">
                <h3 class="text-[13px] font-bold text-[#1C1917]">曲线形态与期限利差</h3>
                <div class="flex items-center gap-3 text-[11px] text-[#78716C]">
                  <span class="inline-flex items-center gap-1">
                    <i class="w-3 h-[2px] bg-[#1C1917]"></i>今日
                  </span>
                  <span class="inline-flex items-center gap-1">
                    <i class="w-3 h-0 border-t border-dashed border-[#A8A29E]"></i>20日前
                  </span>
                </div>
              </div>

            </div>
            $curve_section
          </div>

        <div class="bg-[#FAF8F5] border border-[#E7E5E0] rounded-[6px] px-[18px] py-[15px]">
          <div class="pb-2 border-b border-[#E7E5E0]">
            <h3 class="text-[13px] font-bold text-[#1C1917]">信号复盘</h3>
          </div>
          <div class="mt-2.5 space-y-1.5 text-[12px] text-[#44403C]">
            <div>H5 $cutoffs · $h5</div>
            <div>H1 $h1</div>
          </div>
        </div>

        <div class="bg-[#FAF8F5] border border-[#E7E5E0] border-l-[3px] border-l-[#B45309] rounded-[6px] px-[18px] py-[15px]">
          <div class="flex items-center justify-between gap-2 pb-2 border-b border-[#E7E5E0]">
            <h3 class="text-[13px] font-bold text-[#1C1917]">模型治理</h3>
            <span class="inline-flex items-center px-2 py-0.5 rounded-full bg-[#FBF6EC] border border-[#E8D6B3] text-[#925E18] text-[11px] font-semibold">
              $drift_status
            </span>
          </div>
          <div class="mt-2.5 space-y-1.5 text-[12px] text-[#44403C]">
            <div>$drift_detail</div>
            <div>$action</div>
          </div>
        </div>
      </div>
      </section>

      ${issued_record}
      <footer class="mt-[28px] pt-[12px] border-t border-[#E7E5E0] flex flex-wrap items-center justify-between gap-2 text-[11px] text-[#A8A29E]">
        <span>DM 数据库 · 3/5/10Y AAA、20Y AAA+ · 研究辅助，不构成交易指令</span>
        <span class="font-medium tracking-[0.04em]">02 / 02</span>
      </footer>
    </article>

    $issued_comparison
    <div class="audit-appendix-wrap mx-auto mt-[24px]" style="width: min(940px, 100%);">
      <details class="audit-appendix bg-white border border-[#E4E0D8] rounded-[6px]">
        <summary class="px-6 py-3.5 flex items-center justify-between gap-3 text-[12.5px] font-medium text-[#44403C] hover:text-[#1C1917] transition-colors">
          <span class="inline-flex items-center gap-2">
            <svg class="appendix-chevron transition-transform duration-150 text-[#78716C]" width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
              <polyline points="9 18 15 12 9 6"></polyline>
            </svg>
            <span>展开审计附录：$member_count 模型成员明细 · 重点漂移特征 · 口径说明</span>
          </span>
          <span class="text-[11px] text-[#A8A29E] hidden sm:inline">打印 PDF 自动隐藏</span>
        </summary>

        <div class="px-6 sm:px-10 pb-8 pt-2 border-t border-[#E7E5E0] space-y-7">

          <section class="pt-3">
            <div class="flex flex-wrap items-baseline justify-between gap-2 mb-3">
              <h3 class="text-[14px] font-bold text-[#1C1917]">$member_count 模型成员明细</h3>
              <span class="text-[11.5px] text-[#78716C]">$family</span>
            </div>
            <p class="divergence-note">
              <strong class="text-[#1C1917]">模型一致性：</strong>$divergence
            </p>
            <div class="w-full overflow-x-auto">
              $model_table
            </div>
          </section>

          <section>
            <div class="flex flex-wrap items-baseline justify-between gap-2 mb-3">
              <h3 class="text-[14px] font-bold text-[#1C1917]">重点漂移特征（Top $drift_count）</h3>
              <span class="text-[11.5px] text-[#78716C]">近 20 日相对历史窗口</span>
            </div>
            <div class="w-full overflow-x-auto">
              <table class="swiss-table appendix-table min-w-[540px]">
                <thead>
                  <tr>
                    <th>特征</th>
                    <th class="number">偏移标准差</th>
                    <th class="number">近期均值</th>
                    <th class="number">历史均值</th>
                  </tr>
                </thead>
                <tbody>$drift_rows</tbody>
              </table>
            </div>
          </section>

          <section class="pt-4 border-t border-[#E7E5E0]">
            <h3 class="text-[14px] font-bold text-[#1C1917] mb-3">口径说明</h3>
            <div class="grid grid-cols-1 md:grid-cols-2 gap-6 text-[12px] text-[#44403C] leading-relaxed">
              <div>
                <div class="font-semibold text-[#1C1917] mb-1">主模型与严格方向门槛</div>
                <p class="m-0">
                  预测目标为未来 5 个银行间开市日收益率方向：看多指收益率下行、债价受益（红 ▲），看空指收益率上行、债价承压（绿 ▼）。严格方向信号需同时满足$strict_limits。
                </p>
              </div>
              <div>
                <div class="font-semibold text-[#1C1917] mb-1">精选低频旁路与数据范围</div>
                <p class="m-0">
                  七变量平稳线性公式叠加四期限共振、20 日波动率非高位（≤ P80）、前 5 日信用顺势及 1Y AAA 同业存单 5 日逆风否决；3/5/10Y 为 AAA、20Y 为 AAA+ 中短期票据，独立登记与结算，不影响既有模型及门禁。
                </p>
              </div>
            </div>
          </section>
          $audit_details
        </div>
      </details>
    </div>

  </div>

  <div id="svgTooltip" class="svg-tooltip screen-only" role="status" aria-live="polite"></div>

  <script>
    (function () {
      try {
        var printBtn = document.getElementById("printBtn");
        if (printBtn) {
          printBtn.addEventListener("click", function () {
            window.print();
          });
        }

        var tooltip = document.getElementById("svgTooltip");
        var hits = document.querySelectorAll(".scatter-hit");
        if (tooltip && hits.length) {
          hits.forEach(function (node) {
            node.addEventListener("mouseenter", function (ev) {
              tooltip.replaceChildren();
              (node.getAttribute("data-tip") || "").split("<br>").forEach(function (line, index) {
                if (index) tooltip.appendChild(document.createElement("br"));
                tooltip.appendChild(document.createTextNode(line));
              });
              tooltip.classList.add("is-visible");
              positionTip(ev);
            });
            node.addEventListener("mousemove", positionTip);
            node.addEventListener("mouseleave", function () {
              tooltip.classList.remove("is-visible");
            });
          });
        }

        function positionTip(ev) {
          if (!tooltip) return;
          var offset = 14;
          var x = ev.clientX + offset;
          var y = ev.clientY - 12;
          var rect = tooltip.getBoundingClientRect();
          if (x + rect.width > window.innerWidth - 10) {
            x = ev.clientX - rect.width - offset;
          }
          if (y < 10) {
            y = ev.clientY + offset;
          }
          tooltip.style.left = x + "px";
          tooltip.style.top = y + "px";
        }
      } catch (err) {
        console.error("Report UI helper error:", err);
      }
    })();
  </script>
</body>
</html>""")


_SHADOW_TEMPLATE = Template("""<section class="shadow-section print-avoid" aria-labelledby="shadow-heading">
        <div class="flex flex-wrap items-center justify-between gap-3">
          <div class="flex items-baseline gap-2.5">
            <span class="text-[12px] font-bold text-[#9A6B38] tracking-[0.06em]">02</span>
            <h2 id="shadow-heading" class="text-[15.5px] font-bold text-[#1C1917] tracking-[-0.01em]">精选低频信号</h2>
          </div>
          <span class="inline-flex items-center px-2.5 py-1 rounded-full bg-[#FBF6EC] border border-[#E8D6B3] text-[#925E18] text-[11.5px] font-semibold">
            旁路观察 · ${ncd_badge}
          </span>
        </div>

        <div class="shadow-strip my-[16px] bg-[#FAF8F5] border border-[#E7E5E0] rounded-[6px] grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-[#E7E5E0]">
          <div class="px-[18px] py-[13px]">
            <div class="text-[11px] text-[#78716C]">主轨状态</div>
            <div class="mt-1 flex items-center gap-1.5 text-[14px] font-semibold text-[#1C1917]">
              <span class="w-2 h-2 rounded-full ${dot_class}" aria-hidden="true"></span>
              <span>${state}</span>
            </div>
            <div class="mt-0.5 text-[11px] text-[#78716C]">${mode}</div>
          </div>
          <div class="px-[18px] py-[13px]">
            <div class="text-[11px] text-[#78716C]">1Y 存单核验</div>
            <div class="mt-1 text-[14px] font-semibold text-[#1C1917]" title="$ncd_detail">${ncd}</div>
            <div class="mt-0.5 text-[11px] text-[#78716C]">${ncd_note}</div>
          </div>
          <div class="px-[18px] py-[13px]">
            <div class="text-[11px] text-[#78716C]">${book}</div>
            <div class="mt-1 text-[14px] font-semibold text-[#1C1917]" title="$record_detail">${record}</div>
            <div class="mt-0.5 text-[11px] text-[#78716C]">${recent}</div>
          </div>
        </div>

        <div class="table-scroll w-full overflow-x-auto">
          <table class="swiss-table min-w-[680px]" aria-label="精选低频信号（旁路观察）">
            <thead>
              <tr>
                <th>期限</th>
                <th>当前状态</th>
                <th>方向 / 进度</th>
                <th class="number">SNR · 历史分位</th>
                <th>拦截原因</th>
                <th class="number">利差 · 60/250日分位</th>
              </tr>
            </thead>
            <tbody>$table_rows</tbody>
          </table>
        </div>
      </section>""")


_SHADOW_ROW_TEMPLATE = Template("""<tr>
                <th scope="row" title="$tenor_full">$tenor</th>
                <td>
                  <span class="inline-flex items-center px-2 py-0.5 rounded $state_palette text-[11.5px] font-medium whitespace-nowrap">
                    ${state}
                  </span>
                </td>
                <td>
                  <div class="font-semibold $tone"$date_title>$direction</div>
                  <div class="text-[11px] text-[#78716C] mt-0.5">$detail</div>
                </td>
                <td class="number">
                  <div class="inline-flex flex-col items-end gap-1.5">
                    <span class="font-medium text-[#1C1917]">$score</span>
                    $meter
                  </div>
                </td>
                <td title="$full_reasons">$reasons</td>
                <td class="number">
                  <div class="font-semibold text-[#1C1917]">$spread</div>
                  <div class="text-[11px] text-[#78716C] mt-0.5">$ranks</div>
                </td>
              </tr>""")


def _e(value: Any) -> str:
    return html.escape("" if value is None else str(value))


def _number(value: Any) -> float | None:
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if math.isfinite(result) else None


def _pct(value: Any) -> str:
    number = _number(value)
    return "-" if number is None else f"{number * 100:.1f}%"


def _bp(value: Any) -> str:
    number = _number(value)
    if number is None:
        return "-"
    sign = "+" if number > 0 else ""
    return f"{sign}{number:.1f} bp"


def _yield(value: Any) -> str:
    number = _number(value)
    return "-" if number is None else f"{number:.4f}%"


def _tone(value: Any) -> str:
    text = str(value or "")
    if "看多" in text or "偏多" in text:
        return "bullish"
    if "看空" in text or "偏空" in text:
        return "bearish"
    return "range"


def _change_tone(value: Any) -> str:
    number = _number(value)
    if number is None or abs(number) < 1e-12:
        return "flat"
    return "yield-up" if number > 0 else "yield-down"


def _probabilities(value: Any) -> dict[str, float]:
    source = value if isinstance(value, dict) else {}
    cleaned: dict[str, float] = {}
    for label in PROBABILITY_LABELS:
        number = _number(source.get(label))
        cleaned[label] = min(1.0, max(0.0, number or 0.0))
    return cleaned


def _valid_predictions(report: dict) -> list[dict]:
    return [
        item
        for item in report.get("predictions", [])
        if item.get("ok") and isinstance(item.get("result"), dict)
    ]


def _report_identity(report: dict) -> tuple[str, str]:
    paths = [str(item.get("model_dir", "")).lower() for item in _valid_predictions(report)]
    explicit = report.get("model_edition") or {}
    edition_key = explicit.get("key") if isinstance(explicit, dict) else ""
    _, display_name, detail = edition_identity(paths, edition_key=edition_key)
    return display_name, detail


def _strict_terms(report: dict) -> list[dict]:
    from .daily import DAILY_SIGNAL_MARGIN_VS_RANGE, DAILY_SIGNAL_PROB_THRESHOLD

    tenors = (report.get("market_snapshot") or {}).get("tenors") or []
    by_label = {t.get("label"): t for t in tenors}
    rows = []
    for label in ("3年", "5年", "10年", "20年"):
        tenor = by_label.get(label, {})
        ensemble = tenor.get("ensemble_prediction") or {}
        probabilities = ensemble.get("probabilities") or {}
        probs = {k: _number(probabilities.get(k)) for k in PROBABILITY_LABELS}
        complete = all(v is not None and 0 <= v <= 1 for v in probs.values()) and any(probs.values())
        p_limit = _number(ensemble.get("prob_threshold"))
        m_limit = _number(ensemble.get("margin_threshold"))
        p_limit = DAILY_SIGNAL_PROB_THRESHOLD if p_limit is None else p_limit
        m_limit = DAILY_SIGNAL_MARGIN_VS_RANGE if m_limit is None else m_limit
        direction, symbol, state, tone = "", "—", "is-missing", "range"
        active, p, margin = None, None, None
        if complete:
            direction = "看多" if probs["看多"] >= probs["看空"] else "看空"
            p = probs[direction]
            margin = p - probs["震荡"]
            # Preserve the archived gate decision. Older payloads may only have the probabilities.
            recorded = ensemble.get("is_active")
            if isinstance(recorded, bool):
                active = recorded
            elif ensemble.get("threshold_prediction") in PROBABILITY_LABELS:
                active = ensemble["threshold_prediction"] != "震荡"
            else:
                active = p >= p_limit and margin >= m_limit
            tone = "bullish" if direction == "看多" else "bearish"
            symbol = ("▲" if active else "△") if direction == "看多" else ("▼" if active else "▽")
            state = "is-active" if active else "is-inactive"
        rows.append(dict(label=label, tenor=tenor, probs=probs, p_limit=p_limit, m_limit=m_limit,
                         direction=direction, active=active, p=p, margin=margin, state=state,
                         tone=tone, symbol=symbol))
    return rows


def _strict_signal(report: dict) -> str:
    rows = _strict_terms(report)
    parts = []
    for direction in ("看空", "看多"):
        terms = [r["label"].replace("年", "Y") for r in rows if r["active"] and r["direction"] == direction]
        if terms:
            parts.append("、".join(terms) + " " + direction)
    if not parts:
        return "无有效方向" if any(r["active"] is not None for r in rows) else "暂无数据"
    if all(r["active"] is not None for r in rows) and any(r["active"] is False for r in rows):
        parts.append("余震荡")
    return " · ".join(parts)


def _strict_chart(rows: list[dict]) -> str:
    left, right, top, bottom = 58, 846, 24, 288
    plotted = [r for r in rows if r["p"] is not None]
    limits = {(round(r["p_limit"] * 100, 10), round(r["m_limit"] * 100, 10)) for r in plotted}
    common = len(limits) <= 1
    gate_x, gate_y = next(iter(limits)) if common and limits else (55.0, 5.0)
    xs = [25, 65, gate_x] + [100 * r["p"] for r in plotted]
    ys = [-15, 40, gate_y] + [100 * r["margin"] for r in plotted]
    xmin, xmax = 5 * math.floor(min(xs) / 5), 5 * math.ceil(max(xs) / 5)
    ymin, ymax = 5 * math.floor(min(ys) / 5), 5 * math.ceil(max(ys) / 5)

    def x(v):
        return left + (v - xmin) * (right - left) / (xmax - xmin)

    def y(v):
        return bottom - (v - ymin) * (bottom - top) / (ymax - ymin)

    def line(x1, y1, x2, y2, attrs=""):
        return f'<line x1="{x1:g}" y1="{y1:g}" x2="{x2:g}" y2="{y2:g}" {attrs}/>'

    step_x = 5 if xmax - xmin <= 55 else 10
    step_y = 5 if ymax - ymin <= 60 else 10 if ymax - ymin <= 110 else 20
    x_ticks = {xmin, xmax, 50, *range(math.ceil(xmin / step_x) * step_x, xmax + 1, step_x)}
    y_ticks = {ymin, ymax, 0, *range(math.ceil(ymin / step_y) * step_y, ymax + 1, step_y)}
    if common:
        x_ticks.add(gate_x)
        y_ticks.add(gate_y)
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 880 330" class="block w-full h-auto" role="img" aria-label="严格方向信号门槛二维散点图">',
        '<desc>横轴为看多与看空概率中的较高值，纵轴为该值减去震荡概率。实心符号表示已激活，空心符号表示未激活。</desc>',
        '<defs><pattern id="warmStrictHatch" width="8" height="8" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">'
        '<line x1="0" y1="0" x2="0" y2="8" stroke="#F3DFB5" stroke-width="1.15"/></pattern></defs>',
        '<text x="16" y="14" font-size="11" font-weight="600" fill="#78716C">优势(pp)</text>',
        '<g stroke="#EFECE6" stroke-width="1">',
    ]
    for tick in sorted(y_ticks):
        if tick != 0 and not (common and tick == gate_y):
            parts.append(line(left, y(tick), right, y(tick)))
    for tick in sorted(x_ticks):
        if tick != 50 and not (common and tick == gate_x):
            parts.append(line(x(tick), top, x(tick), bottom))
    parts.append("</g>")
    gx, gy = x(gate_x), y(gate_y)
    if common:
        rect = f'x="{gx:g}" y="{top}" width="{right-gx:g}" height="{gy-top:g}"'
        parts.extend([f'<rect {rect} fill="#FFFBF0"/>', f'<rect {rect} fill="url(#warmStrictHatch)"/>'])
    parts.extend([line(left, y(0), right, y(0), 'stroke="#D6D3CC" stroke-width="1.2"'),
                  line(x(50), top, x(50), bottom, 'stroke="#A8A29E" stroke-width="1.1" stroke-dasharray="4 3"')])
    points = [(x(r["p"] * 100), y(r["margin"] * 100)) for r in plotted]
    occupied = [(cx - 9, cy - 9, 18, 18) for cx, cy in points]

    def overlaps(box, other):
        a, b, w, h = box
        c, d, u, v = other
        return a < c+u+2 and c < a+w+2 and b < d+v+2 and d < b+h+2

    if common:
        dashed = 'stroke="#B45309" stroke-width="1.1" stroke-dasharray="4 3" opacity="0.82"'
        amber = 'stroke="#C27803" stroke-width="1.5"'
        parts.extend([line(left, gy, gx, gy, dashed), line(gx, gy, gx, bottom, dashed),
                      line(gx, top, gx, gy, amber), line(gx, gy, right, gy, amber)])
        # Keep the caption in the template corner unless an actual data point falls there.
        caption = (right-130, top+8, 120, 38)
        candidates = [(bx, by, 120, 38)
                      for by in range(top+8, bottom-38, 42)
                      for bx in range(right-130, left, -124)]
        caption = next((box for box in candidates if not any(overlaps(box, o) for o in occupied)), caption)
        occupied.append(caption)
        parts.append(f'<g transform="translate({caption[0]}, {caption[1]})">'
                     '<rect x="0" y="0" width="120" height="38" rx="5" fill="#FFFFFF" stroke="#E8D6B3" stroke-width="1.1"/>'
                     '<text x="60" y="16" text-anchor="middle" font-size="11.5" font-weight="700" fill="#9A5B13">严格方向信号区</text>'
                     f'<text x="60" y="30" text-anchor="middle" font-size="10" fill="#78716C">≥{gate_x:g}% · ≥{gate_y:+g}pp</text></g>')
    else:
        parts.append(f'<text x="{right}" y="14" text-anchor="end" font-size="11" fill="#78716C">门槛依期限 · 见附录</text>')
    parts.append('<g font-size="10.5" fill="#78716C" text-anchor="end">')
    for tick in sorted(y_ticks, reverse=True):
        accent = ' fill="#B45309" font-weight="700"' if common and tick == gate_y else ""
        parts.append(f'<text x="48" y="{y(tick)+3.5:g}"{accent}>{tick:+g}</text>' if tick
                     else f'<text x="48" y="{y(tick)+3.5:g}"{accent}>0</text>')
    parts.append('</g><g font-size="10.5" fill="#78716C" text-anchor="middle">')
    for tick in sorted(x_ticks):
        color = "#B45309" if common and tick == gate_x else "#1C1917" if tick == 50 else ""
        accent = f' fill="{color}" font-weight="700"' if color else ""
        parts.append(f'<text x="{x(tick):g}" y="309"{accent}>{tick:g}%</text>')
    parts.append("</g>")
    if not plotted:
        parts.append('<text x="452" y="160" text-anchor="middle" font-size="12" fill="#78716C">暂无完整期限概率</text>')

    markers = []
    # Relative placements in the reference spread the four nearby points on opposing sides.
    preferred = {"3年": (16, 10), "5年": (-98, -31), "10年": (-39, 20), "20年": (19, -32)}
    for row, (cx, cy) in zip(plotted, points):
        label, direction, active = row["label"], row["direction"], row["active"]
        bullish = direction == "看多"
        ink = "#B91C1C" if bullish else "#147A53"
        border = "#C83232" if bullish else "#16855A"
        fill = ("#FEF2F2" if bullish else "#ECFDF5") if active else "#FFFFFF"
        w = 80 if label in ("10年", "20年") else 78 if active else 76
        h = 24
        offsets = [preferred[label], (16, 10), (-w-15, -32), (-w/2, 20), (19, -32)]
        offsets.extend((dx, dy) for dy in (-52, 38, -78, 62, -104, 86) for dx in (14, -w-14, -w/2))
        for dx, dy in offsets:
            bx = max(left+2, min(right-w-2, cx+dx))
            by = max(top+1, min(bottom-h-1, cy+dy))
            box = (bx, by, w, h)
            if not any(overlaps(box, other) for other in occupied):
                break
        else:
            slots = ((sx, sy, w, h) for sy in range(top+2, bottom-h, h+4)
                     for sx in range(left+2, right-w, w+4))
            box = min((s for s in slots if not any(overlaps(s, other) for other in occupied)),
                      key=lambda s: (s[0]+w/2-cx)**2 + (s[1]+h/2-cy)**2)
            bx, by = box[:2]
        occupied.append(box)
        ex, ey = min(max(cx, bx), bx+w), min(max(cy, by), by+h)
        length = math.hypot(ex-cx, ey-cy)
        parts.append(line(cx+7*(ex-cx)/length, cy+7*(ey-cy)/length, ex, ey,
                          f'stroke="{border}" stroke-width="1.1"'))
        parts.append(f'<g transform="translate({bx:.2f}, {by:.2f})">'
                     f'<rect class="strict-label" width="{w}" height="{h}" rx="4" fill="{fill}" stroke="{border}" stroke-width="{1.2 if active else 1.1}"/>'
                     f'<text x="{w/2:g}" y="15.5" text-anchor="middle" font-size="11.5" font-weight="{700 if active else 600}" fill="{ink}">{label} {direction}</text></g>')
        sign = -1 if bullish else 1
        half, base, tip = (7, 4.7, 7.4) if active else (6.45, 4.3, 6.9)
        vertices = f"{cx-half:.2f},{cy-sign*base:.2f} {cx+half:.2f},{cy-sign*base:.2f} {cx:.2f},{cy+sign*tip:.2f}"
        status = direction + "已激活" if active else "未激活"
        rating = "AAA+" if label == "20年" else "AAA"
        probabilities = row["probs"]
        tooltip = (f'{label} {rating}｜{status}<br>空 {_pct(probabilities["看空"])} · 多 {_pct(probabilities["看多"])}'
                   f' · 震 {_pct(probabilities["震荡"])}<br>相对震荡优势 {100*row["margin"]:+.1f}pp')
        markers.append(f'<g class="scatter-hit" data-tip="{_e(tooltip)}">')
        if active:
            markers.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="12" fill="{ink}" opacity="0.14"/>')
        markers.append(f'<polygon class="strict-point" points="{vertices}" fill="{ink if active else "#FFFFFF"}" '
                       f'stroke="{"#FFFFFF" if active else ink}" stroke-width="{1.4 if active else 2}" stroke-linejoin="round">'
                       f'<title>{label} {direction} {_pct(row["p"])} · 优势 {100*row["margin"]:+.1f}pp</title></polygon></g>')
    return "".join(parts + markers + ["</svg>"])


def _term_exhibits(report: dict, rows: list[dict] | None = None) -> str:
    rows = _strict_terms(report) if rows is None else rows
    tables = tenor_comparison_tables(report) if report.get("forecast_groups") else {}
    cards = []
    for row in rows:
        label, tenor, active = row["label"], row["tenor"], row["active"]
        tone = row["tone"] + " " + row["state"]
        bullish = row["direction"] == "看多"
        ink = "#B91C1C" if bullish else "#147A53"
        light = "#FEF2F2" if bullish else "#ECFDF5"
        pale = "#FECACA" if bullish else "#A7F3D0"
        rating = "AAA+" if label == "20年" else "AAA"
        status = row["direction"] + "已激活" if active else "未激活" if active is False else "数据待补"
        top_color = ink if active else "#D6D3CC"
        status_theme = (f'bg-[{light}] border-[{pale}] text-[{ink}] font-semibold' if active
                        else 'bg-[#FAF8F5] border-[#E7E5E0] text-[#78716C] font-medium')
        segments, values = [], []
        for side, short, color, bar, css, alignment in (
            ("看多","多","#B91C1C","#C83232","bull",""),
            ("看空","空","#147A53","#16855A","bear","justify-center"),
            ("震荡","震","#78716C","#D6D3D1","range","justify-end"),
        ):
            value = row["probs"][side]
            if row["p"] is not None:
                segments.append(f'<span class="stack-{css} bg-[{bar}]" style="width:{100*value:.5f}%"></span>')
            weight = "font-medium" if side == "震荡" else "font-semibold"
            values.append(f'<span class="inline-flex items-center {alignment} gap-1.5 text-[{color}]">'
                          f'<i class="w-1.5 h-1.5 rounded-full bg-[{bar}]"></i>{short} <strong class="{weight}">{_pct(value)}</strong></span>')
        metrics = []
        for days in (1, 5, 20):
            change = tenor.get(f"change_{days}d_bp")
            movement = _change_tone(change)
            color = {"yield-up": "#147A53", "yield-down": "#B91C1C"}.get(movement, "#1C1917")
            metrics.append(f'<span>{days}D <strong class="font-semibold {movement} text-[{color}]">{_bp(change).replace(" bp","bp")}</strong></span>')
        spread = _bp(tenor.get("spread_latest_bp")).replace(" bp", "bp")
        metrics.append(f'<span>利差 <strong class="font-semibold text-[#1C1917]">{spread}</strong></span>')
        if tables:
            breakdown = tables[label]
        else:
            breakdown = f'<div class="term-probs flex items-center justify-between mt-2 text-[11.5px]">{"".join(values)}</div>'
        card = f"""
        <div class="term-card {tone} bg-white border border-[#E7E5E0] border-t-[3px] border-t-[{top_color}] rounded-[6px] px-[16px] py-[14px]">
          <div class="term-header flex items-center justify-between gap-2">
            <div class="flex items-baseline gap-1.5"><span class="text-[14.5px] font-bold text-[#1C1917]">{label}</span>
              <span class="text-[11px] font-medium text-[#78716C]">{rating}</span>
              <span class="term-yield ml-1.5 text-[17px] font-bold text-[#1C1917]">{_yield(tenor.get("latest_yield"))}</span></div>
            <span class="term-status {tone} inline-flex items-center px-2 py-0.5 rounded-full border text-[11px] whitespace-nowrap {status_theme}">{"基线模型严格口径 · " if tables else ""}{row["symbol"]} {status}</span></div>
          <div class="mt-[12px] mb-[11px]">
            <div class="stack-track flex h-[6px] w-full rounded-full overflow-hidden gap-[1.5px] bg-[#F0EDE7]" aria-hidden="true">{"".join(segments)}</div>
            {breakdown}</div>
          <div class="term-metrics border-t border-[#F0EDE7] pt-[9px] flex flex-wrap items-center justify-between gap-2 text-[11.5px] text-[#78716C]">{"".join(metrics)}</div>
        </div>"""
        cards.append('<article class="exhibit">' + card + "</article>")
    return "\n".join(cards)


def _strict_overview(report: dict) -> str:
    rows = _strict_terms(report)
    headline = []
    for direction, color in (("看空", "#147A53"), ("看多", "#B91C1C")):
        terms = [r["label"] for r in rows if r["active"] and r["direction"] == direction]
        if terms:
            headline.append(f'{"、".join(terms)}激活<span class="text-[{color}]">{direction}</span>')
    missing = sum(r["active"] is None for r in rows)
    if not headline:
        headline.append("四期限数据待补" if missing == 4 else "严格方向观望")
    if 0 < missing < 4:
        headline.append(f'{("零", "一", "两", "三")[missing]}期限数据待补')
    shadow = report.get("selective_shadow") or {}
    if shadow.get("status") == "ok":
        shadow_state = shadow.get("market_state")
        outcome = {"ACTION_STRONG": "出手", "ACTION_STANDARD": "出手", "IN_FLIGHT": "在途跟踪",
                   "LOW_VOL_CARRY": "观望", "ABSTAIN_GUARD": "观望"}.get(shadow_state, "数据待补")
        headline.append("精选旁路" + outcome)
    elif shadow.get("status") == "error":
        headline.append("精选旁路未出具")
    divider = '<span class="mx-2 text-[#D6D3CC] font-normal">·</span>'
    pills = []
    for row in rows:
        label, tenor, active = row["label"], row["tenor"], row["active"]
        tone = row["tone"] + " " + row["state"]
        bullish = row["direction"] == "看多"
        ink = "#B91C1C" if bullish else "#147A53"
        light = "#FEF2F2" if bullish else "#ECFDF5"
        pill_theme = (f'bg-[{light}] border-[{ink}] text-[{ink}] font-bold' if active
                      else 'bg-white border-[#D6D3CC] text-[#78716C] font-medium')
        value = _pct(row["p"]) if row["p"] is not None else "待补"
        pills.append(f'<span class="hero-pill {tone} inline-flex items-center justify-center px-3 py-1.5 rounded-full border text-[12px] whitespace-nowrap {pill_theme}">'
                     f'{label} {row["symbol"]} {value}</span>')
    legend = []
    for label, points, color, active in (
        ("看多·已激活", "5,1.2 9,8.6 1,8.6", "#B91C1C", True),
        ("看多·未激活", "5,1.5 8.8,8.4 1.2,8.4", "#B91C1C", False),
        ("看空·已激活", "1,1.4 9,1.4 5,8.8", "#147A53", True),
        ("看空·未激活", "1.2,1.6 8.8,1.6 5,8.5", "#147A53", False),
    ):
        paint = f'fill="{color}"' if active else f'fill="#FFFFFF" stroke="{color}" stroke-width="1.3"'
        legend.append(f'<span class="inline-flex items-center gap-1.5"><svg width="10" height="10" viewBox="0 0 10 10" aria-hidden="true">'
                      f'<polygon points="{points}" {paint}/></svg>{label}</span>')
    return f"""
    <section class="strict-hero mt-[24px] bg-[#FAF8F5] border border-[#E7E5E0] border-l-[4px] border-l-[#9A6B38] rounded-[6px] px-5 sm:px-6 py-[18px] flex flex-col md:flex-row md:items-center md:justify-between gap-5 print-avoid" aria-label="今日综合结论">
      <div class="hero-copy"><div class="hero-kicker text-[11px] font-semibold text-[#9A6B38] tracking-[0.04em]">{"基线模型严格方向 · 精选旁路" if report.get("forecast_groups") else "今日综合结论"}</div>
        <h1 class="mt-1 text-[22px] font-bold leading-snug text-[#1C1917] tracking-[-0.02em]">{divider.join(headline)}</h1></div>
      <div class="hero-pills grid grid-cols-2 gap-2 shrink-0">{"".join(pills)}</div></section>
    <section class="strict-section mt-[30px] print-avoid" aria-labelledby="threshold-heading">
      <div class="strict-heading flex flex-wrap items-baseline justify-between gap-3 mb-[12px]">
        <div class="strict-title flex items-baseline gap-2.5"><span class="text-[12px] font-bold text-[#9A6B38] tracking-[0.06em]">01</span>
          <h2 id="threshold-heading" class="text-[15.5px] font-bold text-[#1C1917] tracking-[-0.01em]">严格方向信号门槛</h2></div>
        <div class="strict-legend flex flex-wrap items-center gap-[14px] text-[11.5px] text-[#44403C]">{"".join(legend)}</div></div>
      <div class="threshold-chart w-full">{_strict_chart(rows)}</div></section>
    <section class="term-cards mt-[20px] grid grid-cols-1 sm:grid-cols-2 gap-[16px] print-avoid" aria-label="四期限状态卡片">{_term_exhibits(report, rows)}</section>"""


def _reflection_table(report: dict) -> str:
    reflection = report.get("daily_reflection") or {}
    previous_close = report.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC
    h5 = ""
    governance = report.get("model_governance") or {}
    entries = governance.get("latest_h5_evaluations", governance.get("latest_multi_horizon_evaluations", []))
    h5_rows = [entry for entry in entries if entry.get("horizon_days") == 5]
    if previous_close or h5_rows:
        lines = h5_review_lines(report) if previous_close else []
        cutoffs = lines[0] if lines and lines[0].startswith("本期各期限") else ""
        descriptions = lines[1:] if cutoffs else lines
        body = []
        for i, entry in enumerate(h5_rows):
            limit = _number(entry.get("neutral_bp"))
            hit = entry.get("model_class_hit")
            outcome = ("命中" if hit else "未命中") if isinstance(hit, bool) else entry.get("reflection_result")
            label = descriptions[i] if previous_close else entry.get("tenor_label")
            cells = [entry.get("tenor_label"), entry.get("signal_date"), entry.get("valuation_date"),
                     entry.get("realized_date"), "—" if limit is None else f"{limit:.6g} bp",
                     _bp(entry.get("realized_change_bp")), entry.get("predicted_model_class") or entry.get("display_prediction"),
                     entry.get("actual_direction"), outcome]
            values = "".join(f'<td class="number">{_e(v)}</td>' if j in (4, 5) else f'<td>{_e(v or "—")}</td>'
                             for j, v in enumerate(cells))
            body.append(f'<tr aria-label="{_e(label)}">{values}</tr>')
        if not body:
            body.append('<tr><td colspan="9" class="empty">本期暂无已完成评分的H5记录。</td></tr>')
        h5 = (f'<h3>{"H5模型三类复盘" if previous_close else "H5复盘"}</h3><p>{_e(cutoffs)}</p>'
              '<div class="table-scroll"><table><thead><tr><th>期限</th><th>发报日</th><th>估值起点</th><th>第五日终</th>'
              '<th class="number">阈值</th><th class="number">变动</th><th>模型判断</th><th>实际方向</th><th>结果</th>'
              f'</tr></thead><tbody>{"".join(body)}</tbody></table></div><h3>H1启发式短期复盘</h3>')
    rows: list[str] = []
    for item in reflection.get("latest_evaluations") or []:
        result = str(item.get("reflection_result") or "待复盘")
        rows.append(
            f"""
            <tr>
              <th scope="row">{_e(item.get('tenor_label') or item.get('target_col'))}</th>
              <td>{_e(item.get('display_prediction') or '-')}</td>
              <td>{_e(item.get('actual_direction') or '-')}</td>
              <td class="number {_change_tone(item.get('realized_change_bp'))}">{_bp(item.get('realized_change_bp'))}</td>
              <td><span class="result-mark {_tone(result)}">{_e(result)}</span></td>
              <td>{_e(item.get('reflection_reason') or '-')}</td>
            </tr>
            """
        )
    if not rows:
        rows.append('<tr><td colspan="6" class="empty">暂无到期信号可复盘。</td></tr>')
    summary = reflection.get("summary") or {}
    return f"""
    {h5}
    <div class="section-lead">
      <strong>{_e(summary.get('plain') or '暂无可复盘样本。')}</strong>
      <span>待复盘 {_e(summary.get('pending_count', 0))} 条 · 本次新增信号 {_e(reflection.get('today_signal_count', 0))} 条</span>
    </div>
    <div class="table-scroll">
      <table>
        <thead><tr><th>期限</th><th>{'当期展示' if previous_close else '昨日判断'}</th><th>实际方向</th><th class="number">收益率变化</th><th>复盘结果</th><th>原因解释</th></tr></thead>
        <tbody>{''.join(rows)}</tbody>
      </table>
    </div>
    <p class="source">复盘规则：次日收益率变化绝对值不超过 {_e(reflection.get('neutral_bp', 1.0))} bp 记为震荡；“震荡偏多/偏空”若主判断兑现而偏向未兑现，记为基本对。</p>
    """


def _drift_rows(features: list[dict]) -> str:
    rows = []
    for i, item in enumerate(features):
        cells = []
        for key in ("mean_shift_z", "recent_mean", "baseline_mean"):
            value = _number(item.get(key))
            numeric_class = "number"
            if key == "mean_shift_z":
                numeric_class += " font-semibold text-[#B45309]" if i < 3 else " font-medium text-[#1C1917]"
                text = f"{value:+.2f}" if value is not None else "—"
            else:
                text = f"{value:.4f}" if value is not None else "—"
            cells.append(f'<td class="{numeric_class}">{text}</td>')
        rows.append(f'<tr><th scope="row">{_e(item.get("feature"))}</th>{"".join(cells)}</tr>')
    return "".join(rows) or '<tr><td colspan="4">暂无漂移特征。</td></tr>'


def _model_name(model_dir: Any) -> str:
    path = str(model_dir or "").lower()
    if "gru" in path:
        return "GRU（门控循环网络）"
    if "transformer" in path:
        return "Transformer（注意力网络）"
    if "tcn" in path:
        if "seed2024" in path:
            return "TCN（种子 2024）"
        if "seed2025" in path:
            return "TCN（种子 2025）"
        if "seed2026" in path:
            return "TCN（种子 2026）"
        return "TCN（时序卷积网络）"
    return "神经网络模型"


def _tenor_from_target(target: Any) -> str:
    text = str(target or "")
    for tenor in ("20年", "10年", "5年", "3年"):
        if tenor in text:
            return tenor
    return "-"


def _model_table(report: dict) -> str:
    rows: list[str] = []
    for item in _valid_predictions(report):
        result = item.get("result") or {}
        history = item.get("history_stats") or {}
        probabilities = _probabilities(result.get("probabilities"))
        rows.append(
            f"""
            <tr>
              <th scope="row">{_e(_tenor_from_target(result.get('target_col')))}</th>
              <td>{_e(_model_name(item.get('model_dir')))}</td>
              <td><span class="result-mark {_tone(result.get('prediction'))}">{_e(result.get('prediction') or '-')}</span></td>
              <td class="number">{_pct(probabilities.get('看空'))}</td>
              <td class="number">{_pct(probabilities.get('看多'))}</td>
              <td class="number">{_pct(probabilities.get('震荡'))}</td>
              <td class="number">{_pct(history.get('accuracy'))}</td>
              <td class="number">{_pct(history.get('macro_f1'))}</td>
              <td>{_e(history.get('test_start') or '-')} 至 {_e(history.get('test_end') or '-')}</td>
            </tr>
            """
        )
    return f"""
    <div class="table-scroll">
      <table class="model-table swiss-table appendix-table min-w-[700px]">
        <thead><tr><th>期限</th><th>模型</th><th>本期判断</th><th class="number">看空</th><th class="number">看多</th><th class="number">震荡</th><th class="number">历史准确率</th><th class="number">宏观 F1</th><th>检验区间</th></tr></thead>
        <tbody>{''.join(rows) if rows else '<tr><td colspan="9" class="empty">暂无模型结果。</td></tr>'}</tbody>
      </table>
    </div>
    <p class="source">历史指标来自各模型保存的独立检验集；不同模型的样本与训练设置可能不同，不应仅凭单一指标横向排名。</p>
    """


_SHADOW_STATES = {
    "ACTION_STRONG": "明确出手 · 一级强信号", "ACTION_STANDARD": "明确出手 · 常规精选",
    "IN_FLIGHT": "在途跟踪", "LOW_VOL_CARRY": "低波票息期", "ABSTAIN_GUARD": "分歧/高波观望期",
}
_SHADOW_TENORS = {"AAA3Y": "3Y", "AAA5Y": "5Y", "AAA10Y": "10Y", "AAAp20Y": "20Y（AAA+）"}


def _shadow_direction(sign):
    return {1: "看空", -1: "看多"}.get(sign, "无方向")


def _shadow_markdown_row(row, end):
    state = row["state"]
    if state in ("ACTION_STRONG", "ACTION_STANDARD"):
        detail = f"{_shadow_direction(row['direction'])} · 预期 {_bp(row['pred_bp'])} · 到期 {end}"
    elif state == "IN_FLIGHT":
        flight = row["flight"]
        detail = (f"{_shadow_direction(flight['direction'])} · 第 {flight['day']}/5 天 · 已兑现 "
                  f"{_bp(flight['directed_bp'])} · 原发报 {flight['signal_date']} · 起点 "
                  f"{flight['valuation_date']} · 到期 {flight['evaluation_end_date']}")
        if flight.get("warning"):
            detail += " · 动能衰减预警"
    else:
        detail = f"{row['agreement_count']}/4 期限与本期限同向"
    snr = _number(row.get("snr"))
    score = f"{snr:.2f} · {_pct(row['snr_pct'])}" if snr is not None else "—"
    spread = f"{_bp(row['spread_bp'])} · {_pct(row['spread_pct60'])} / {_pct(row['spread_pct250'])}"
    return [_SHADOW_TENORS[row["tenor"]], _SHADOW_STATES[state], detail, score,
            "、".join(row.get("reasons") or []) or "—", spread]


def _shadow_html_row(row, end):
    state = row["state"]
    sign = row["direction"]
    status = _SHADOW_STATES[state]
    reason_items = row.get("reasons") or []
    reasons = "、".join(reason_items) or "—"
    brief_reasons = "、".join(reason_items[:2]) + "…" if len(reason_items) > 2 else reasons
    detail = f"预计 {_bp(row['pred_bp'])}"
    date_note = ""
    if state in ("ACTION_STRONG", "ACTION_STANDARD"):
        direction = _shadow_direction(sign)
        detail += f" · 到期 {end}"
    elif state == "IN_FLIGHT":
        flight = row["flight"]
        sign = flight["direction"]
        direction = f"在途第 {flight['day']}/5 日 · {_shadow_direction(sign)}"
        detail = f"已兑现 {_bp(flight['directed_bp'])}"
        if flight.get("warning"):
            detail += " · 动能衰减预警"
        date_note = (f'原发报 {flight["signal_date"]} · 起点 {flight["valuation_date"]} · 到期 {flight["evaluation_end_date"]}')
    else:
        tilt = {1: "公式偏空", -1: "公式偏多"}.get(sign, "公式暂无方向")
        agreement = f"{row['agreement_count']}/4 同向"
        if row["agreement_count"] < 4 and "up_count" in row and "down_count" in row:
            agreement = f"{row['down_count']}多{row['up_count']}空"
        direction = f"{tilt} · {agreement}"
        if state == "ABSTAIN_GUARD":
            status = "高波观望" if "高波动" in reasons else "分歧观望"
    palette = "bg-[#FAF8F5] border border-[#E7E5E0] text-[#78716C]"
    if state == "ABSTAIN_GUARD":
        palette = "bg-[#FBF6EC] border border-[#E8D6B3] text-[#925E18]"
    elif state in ("ACTION_STRONG", "ACTION_STANDARD"):
        palette = ("bg-[#ECFDF5] border border-[#A7F3D0] text-[#147A53]" if sign == 1 else
                   "bg-[#FEF2F2] border border-[#FECACA] text-[#B91C1C]")
    snr, pct = _number(row.get("snr")), _number(row.get("snr_pct"))
    meter = ""
    if pct is not None:
        width = _pct(max(0, min(1, pct)))
        meter = (f'<span class="snr-meter" title="历史分位 {_pct(pct)}｜出手门槛 80%">'
                 f'<i class="snr-meter-fill" style="width: {width};"></i>'
                 '<span class="snr-meter-tick shadow-tick" title="80% 出手线"></span></span>')
    tenor = _SHADOW_TENORS[row["tenor"]]
    tenor_html = ('20Y <span class="font-normal text-[#78716C] text-[11px]">AAA+</span>'
                  if row["tenor"] == "AAAp20Y" else _e(tenor))
    return _SHADOW_ROW_TEMPLATE.substitute(
        tenor=tenor_html, tenor_full=_e(tenor), state=_e(status), state_palette=palette,
        tone=_tone(_shadow_direction(sign)), direction=_e(direction), detail=_e(detail),
        date_title=f' title="{_e(date_note)}"' if date_note else "",
        full_reasons=_e(reasons), reasons=_e(brief_reasons.replace("高波动一票否决", "高波动否决")),
        score=f"{snr:.2f} · {_pct(pct)}" if snr is not None else "—", meter=meter, spread=_bp(row.get("spread_bp")),
        ranks=f"60日 {_pct(row.get('spread_pct60'))} / 250日 {_pct(row.get('spread_pct250'))}",
    )


def _shadow_ncd_note(shadow):
    rows = shadow.get("rows") or []
    receipt = (rows[0].get("ncd_receipt") or {}) if rows else {}
    if shadow["ncd_status"] == "verified":
        note = "归档终值已核验" if shadow.get("mode") == "replay" else "当期终值已核验"
        seen = receipt.get("first_seen_time")
        return f"{note} · 收件日 {str(seen)[:10]}" if seen else note
    missing = receipt.get("missing_dates") or []
    if missing:
        return f"五日窗口缺 {len(missing)} 个收盘值"
    return shadow.get("ncd_reason") or "五日变动缺少可用收盘值"


def selective_shadow_section(report, *, markdown=False):
    shadow = report.get("selective_shadow")
    if not shadow:
        return ""
    title = "精选低频信号（旁路观察）"
    footnote = "旁路前瞻观察独立登记与结算，既有模型的预测与发报门禁照常生效。"
    headers = ["期限", "当前状态", "方向 / 在途进度", "SNR · 历史分位", "拒识 / 否决原因", "信用利差 · 60 / 250 日分位"]
    rows = shadow.get("rows", []) if shadow.get("status") == "ok" else []
    if shadow.get("status") == "ok":
        state = shadow["market_state"]
        stats = shadow["statistics"]["primary"]
        if stats["n"]:
            record = f"{_pct(stats['win_rate'])}（{stats['correct']}/{stats['n']}）"
        else:
            record = "待首笔非零结算（0 笔）"
        replay = shadow.get("mode") == "replay"
        if shadow["ncd_status"] == "verified":
            ncd = "归档终值已核验" if replay else "当期已核验"
        else:
            ncd = "核验缺失，按纯曲线放行"
        mode = "离线回放样张 · " if replay else ""
        book = "回放账本累计" if replay else "前瞻累计"
        recent = f"近 {stats['recent_sessions']} 个开市日" if stats.get("recent_sessions") else "近期"
        summary = (f"{mode}主轨 {_SHADOW_STATES.get(state, state)}　｜　1Y 存单 {ncd}"
                   f"　｜　{book} {record} · {recent} {stats['recent_n']} 笔")
    else:
        summary = f"旁路本期未出具结果。{shadow.get('reason') or '旁路执行异常。'}"
    if markdown:
        def cell(value):
            return _e(value).replace("|", "&#124;").replace("\n", " ")
        lines = ["## " + title, "", cell(summary), ""]
        if rows:
            lines += ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
            for row in rows:
                cells = [cell(v) for v in _shadow_markdown_row(row, shadow["evaluation_end_date"])]
                pct = _number(row["snr_pct"])
                if pct is not None:
                    ticks = round(10 * max(0, min(1, pct)))
                    cells[3] += " " + "━" * ticks + "─" * (10 - ticks)
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        return "\n".join([*lines, footnote, "", ""])
    if shadow.get("status") != "ok":
        return ('<section class="shadow-section print-avoid" aria-labelledby="shadow-heading">'
                '<h2 id="shadow-heading" class="text-[15.5px] font-bold text-[#1C1917]">精选低频信号</h2>'
                f'<div class="text-[12px] text-[#78716C]">{_e(summary)}</div></section>')
    verified = shadow["ncd_status"] == "verified"
    receipt_note = _shadow_ncd_note(shadow)
    note = receipt_note if verified or not shadow.get("valuation_date") else f"估值日 {shadow['valuation_date']}"
    ncd_detail = ncd if ncd == receipt_note else f"{ncd} · {receipt_note}"
    return _SHADOW_TEMPLATE.substitute(
        ncd_badge="1Y存单已核验" if verified else "1Y存单缺失放行",
        dot_class="bg-[#B45309] shrink-0" if state == "ABSTAIN_GUARD" else "bg-[#1C1917] shrink-0",
        state=_e(_SHADOW_STATES.get(state, state)), mode="离线回放样张" if replay else "前瞻实盘",
        ncd="已核验" if verified else "缺失 · 纯曲线放行", ncd_detail=_e(ncd_detail), ncd_note=_e(note),
        book=book + "结算", record=_e(record) if stats["n"] else "0 笔（待首笔结算）", record_detail=_e(record),
        recent=f"近 {_e(stats.get('recent_sessions', 60))} 日 {_e(stats['recent_n'])} 笔",
        table_rows="".join(_shadow_html_row(row, shadow["evaluation_end_date"]) for row in rows),
    )


def _h5_digest(report: dict, tenors: list[dict]) -> tuple[str, str]:
    governance = report.get("model_governance") or {}
    records = governance.get("latest_h5_evaluations", governance.get("latest_multi_horizon_evaluations"))
    settled = [row for row in (records or []) if row.get("horizon_days") == 5]
    if settled and all(isinstance(row.get("model_class_hit"), bool) for row in settled):
        hits = sum(row["model_class_hit"] for row in settled)
        result = f"本期命中 {hits}/{len(settled)}"
    elif settled:
        result = f"本期结算 {len(settled)} 笔"
    else:
        result = "本期无结算" if records is not None else "暂无结算数据"

    if report.get("feature_spec_version") != PREVIOUS_CLOSE_SPEC:
        return result, "启发式复盘"
    cutoffs = []
    for tenor in tenors:
        members = (tenor.get("ensemble_prediction") or {}).get("model_count", 0)
        theta = _member_threshold(report, tenor.get("credit_col", ""), members)
        if theta is not None:
            cutoffs.append(theta * 100)
    threshold = "训练阈值待核"
    if cutoffs:
        lo, hi = min(cutoffs), max(cutoffs)
        scope = "部分期限" if len(cutoffs) < len(tenors) else ""
        band = f"{lo:.3g}" if lo == hi else f"{lo:.3g}–{hi:.3g}"
        threshold = f"{scope}训练阈值 {band} bp"
    return result, threshold


def _h1_digest(report: dict) -> str:
    reflection = report.get("daily_reflection") or {}
    latest = reflection.get("latest_evaluations") or []
    if latest:
        results = [row.get("reflection_result") for row in latest]
        return (f"本期 {len(results)} 笔 · 兑现 {results.count('对了')} · "
                f"基本对 {results.count('基本对')} · 未兑现 {results.count('错了')}")
    pending = (reflection.get("summary") or {}).get("pending_count")
    return f"本期无结算 · 待复盘 {pending} 笔" if pending is not None else "暂无复盘数据"


def _drift_digest(governance: dict) -> tuple[str, str]:
    drift = governance.get("data_drift") or {}
    status = drift.get("status") or "暂无漂移数据"
    features = [row for row in drift.get("top_features") or [] if _number(row.get("mean_shift_z")) is not None]
    if not features:
        return status, status
    extreme = max(features, key=lambda row: abs(float(row["mean_shift_z"])))
    shift = f"{float(extreme['mean_shift_z']):+.2f}σ"
    name = str(extreme.get("feature") or "最大偏移项")
    for prefix, label in (("中债中短期票据到期收益率_AAA__", "AAA "),
                          ("中债中短期票据到期收益率_AAA+__", "AAA+ ")):
        if name.startswith(prefix):
            name = label + name.removeprefix(prefix).replace("_", " ")
            break
    return f"{status} {shift}", f"{status} {shift} · {name}"


def _threshold_caption(tenors: list[dict]) -> tuple[str, str]:
    from .daily import DAILY_SIGNAL_MARGIN_VS_RANGE, DAILY_SIGNAL_PROB_THRESHOLD

    limits = set()
    for tenor in tenors:
        ensemble = tenor.get("ensemble_prediction") or {}
        p = _number(ensemble.get("prob_threshold"))
        m = _number(ensemble.get("margin_threshold"))
        if p is not None and m is not None:
            limits.add((p, m))
    if len(limits) > 1:
        return "门槛依期限 · 见附录", "各期限门槛见附录"
    p, m = next(iter(limits), (DAILY_SIGNAL_PROB_THRESHOLD, DAILY_SIGNAL_MARGIN_VS_RANGE))
    return f"门槛 {p*100:g}% / 优势 {m*100:g}pp", f"{p*100:g}% / {m*100:g}pp"


def _driver_bars(tenors: list[dict]) -> str:
    rows = []
    bounds = [0.0]
    for tenor in tenors:
        total = _number(tenor.get("change_20d_bp"))
        spread = _number(tenor.get("spread_change_20d_bp"))
        gov = total - spread if total is not None and spread is not None else None
        rows.append((str(tenor["label"]), total, gov, spread))
        bounds.extend(v for v in (total, gov, spread) if v is not None)
    low, high = min(bounds), max(bounds)
    # Half a tick of padding leaves space for printed values on both ends.
    tick_guess = (high-low)/3 if high != low else 1.0
    power = 10 ** math.floor(math.log10(tick_guess))
    tick = max(1, round(tick_guess / power)) * power
    domain_low, domain_high = low - tick/2, high + tick/2
    def x(value):
        return 52 + 240 * (value-domain_low)/(domain_high-domain_low)

    zero = x(0)
    steps = range(math.floor(low/tick), math.ceil(high/tick)+1)
    parts = ['<svg viewBox="0 0 380 192" class="block w-full h-auto" role="img" aria-labelledby="driver-title">',
             '<title id="driver-title">四期限国债与信用利差的20日变动，单位 bp</title>',
             '<g stroke="#EAE6DF" stroke-width="1">']
    for i in steps:
        if i:
            px = x(i*tick)
            parts.append(f'<line x1="{px:.2f}" x2="{px:.2f}" y1="12" y2="168"/>')
    parts.extend(['</g>',f'<line x1="{zero:.2f}" x2="{zero:.2f}" y1="10" y2="170" stroke="#A8A29E" stroke-width="1.2"/>',
                  '<g font-size="10" fill="#78716C" text-anchor="middle">'])
    for i in steps:
        if i == 0:
            parts.append(f'<text x="{zero:.2f}" y="185" fill="#1C1917" font-weight="600">0 bp</text>')
        else:
            parts.append(f'<text x="{x(i*tick):.2f}" y="185">{i*tick:+g}</text>')
    parts.append('</g>')
    fallback = []
    for index, (term, total, gov, spread) in enumerate(rows):
        label = _e(term.replace("年", "Y"))
        center = 32 + 39 * index
        if gov is not None:
            note = f"国债 {gov:+.2f} bp · 信用利差 {spread:+.2f} bp · 净变动 {total:+.2f} bp"
        elif total is not None:
            note = f"利差20日变动缺失，仅展示净变动 {total:+.2f} bp"
            fallback.append(label)
        elif spread is not None:
            note = f"缺少信用债20日变动，仅展示信用利差 {spread:+.2f} bp"
        else:
            note = "缺少信用债20日变动"
        detail = [f"{_e(term)} {'AAA+' if term == '20年' else 'AAA'}｜近20日拆解"]
        for name, value in (("国债利率端", gov), ("信用利差端", spread), ("信用债净变动", total)):
            detail.append(f"{name} {value:+.1f} bp" if value is not None else f"{name} 待核")
        tip = _e("<br>".join(detail))
        parts.append(f'<g class="scatter-hit" data-tip="{tip}"><title>{label} · {note}</title>'
                     f'<text x="2" y="{center+5}" font-size="11.5" font-weight="700" fill="#1C1917">{label}</text>')
        for value, dy, fill, ink in ((gov, -11, "#57534E", "#57534E"), (spread, 1, "#C27803", "#9A5B13")):
            if value is None:
                continue
            end = x(value)
            sign = 1 if value >= 0 else -1
            weight = ' font-weight="600"' if dy > 0 else ""
            parts.append(f'<rect x="{min(zero,end):.2f}" y="{center+dy}" width="{abs(end-zero):.2f}" height="9.5" rx="2" fill="{fill}"/>'
                         f'<text x="{end+4*sign:.2f}" y="{center+dy+8}" text-anchor="{"start" if sign>0 else "end"}" font-size="9.5"{weight} fill="{ink}">{value:+.1f}</text>')
        if total is not None:
            parts.append(f'<circle cx="{x(total):.2f}" cy="{center}" r="3.4" fill="#1C1917" stroke="#FAF8F5" stroke-width="1.3"/>')
        net = "—" if total is None else f"{total:+.1f} bp"
        ink = "#78716C" if not total else "#147A53" if total > 0 else "#B91C1C"
        parts.append(f'<text x="378" y="{center+4.5}" text-anchor="end" font-size="11" font-weight="700" fill="{ink}">{net}</text></g>')
    parts.append("</svg>")
    if fallback:
        parts.append(f'<p class="text-[11px] text-[#78716C]">{"、".join(fallback)} 缺利差20日变动，仅展示总变动。</p>')
    return "".join(parts)


def _curve_section(tenors: list[dict]) -> str:
    labels = [_e(t["label"].replace("年", "Y")) for t in tenors]
    current = [_number(t.get("latest_yield")) for t in tenors]
    changes = [_number(t.get("change_20d_bp")) for t in tenors]
    prior = [v - d / 100 if v is not None and d is not None else None for v, d in zip(current, changes)]
    values = [v for v in current + prior if v is not None]
    plot = ['<div class="mt-2.5 w-full"><svg viewBox="0 0 380 116" class="block w-full h-auto" role="img" aria-labelledby="curve-title">',
            '<title id="curve-title">当日与20日前的信用收益率截面，单位 %</title>']
    xs = [64, 158, 252, 346]
    if values:
        low, high = min(values), max(values)
        pad = max((high - low) * .05, .01)
        rough_step = max((high - low + 2 * pad) / 4, .01)
        power = 10 ** math.floor(math.log10(rough_step))
        step = next(k for k in (1, 2, 5, 10) if k * power >= rough_step) * power
        first, last = math.floor((low-pad)/step), math.ceil((high+pad)/step)
        def y(value):
            return 14 + 80 * (last*step - value)/((last-first)*step)

        ticks = [i*step for i in range(last, first-1, -1)]
        plot.append('<g stroke="#EAE6DF" stroke-width="0.9">')
        for v in ticks:
            plot.append(f'<line x1="44" x2="366" y1="{y(v):.2f}" y2="{y(v):.2f}"/>')
        plot.append('</g><g font-size="9.5" fill="#78716C" text-anchor="end">')
        for v in ticks:
            plot.append(f'<text class="axis-label" x="38" y="{y(v)+3.5:.2f}">{v:.2f}%</text>')
        plot.append('</g>')

        def runs(series):
            # Separate subpaths at missing endpoints so neither line nor fill bridges gaps.
            group = []
            for i, value in enumerate(series):
                if value is None:
                    if len(group) >= 2:
                        yield group
                    group = []
                else:
                    group.append(i)
            if len(group) >= 2:
                yield group

        def coords(series, indices):
            return " ".join(f"{xs[i]},{y(series[i]):.2f}" for i in indices)

        for group in runs(prior):
            plot.append(f'<polygon points="{coords(current,group)} {coords(prior,reversed(group))}" fill="#F3DFB5" opacity="0.45"/>')
        for name, series, color in (("20日前",prior,"#A8A29E"),("当日 V",current,"#1C1917")):
            historic = series is prior
            style = 'stroke-width="1.5" stroke-dasharray="4 3"' if historic else 'stroke-width="2" stroke-linejoin="round"'
            for group in runs(series):
                plot.append(f'<polyline fill="none" stroke="{color}" {style} points="{coords(series,group)}"/>')
            dots = 'fill="#FAF8F5" stroke="#A8A29E" stroke-width="1.4"' if historic else 'fill="#1C1917" stroke="#FAF8F5" stroke-width="1.2"'
            plot.append(f'<g {dots}>')
            for px, label, value in zip(xs, labels, series):
                if value is not None:
                    plot.append(f'<circle cx="{px}" cy="{y(value):.2f}" r="{2.6 if historic else 3.2}">'
                                f'<title>{label} {name} {value:.4f}%</title></circle>')
            plot.append('</g>')
        plot.append('<g font-size="9.5" font-weight="600" fill="#1C1917" text-anchor="middle">')
        for px, value in zip(xs, current):
            if value is not None:
                plot.append(f'<text class="curve-value" x="{px}" y="{y(value)-10:.2f}">{value:.2f}%</text>')
        plot.append('</g>')
    else:
        plot.append('<text x="200" y="55" text-anchor="middle">暂无截面收益率</text>')
    plot.append('<g font-size="10" fill="#78716C" text-anchor="middle">')
    for px, label in zip(xs, labels):
        plot.append(f'<text x="{px}" y="110">{label}</text>')
    plot.append('</g></svg></div><div class="slope-strip mt-2 pt-2 border-t border-[#E7E5E0] grid grid-cols-3 gap-2 text-[11.5px]">')
    for i in range(1, len(tenors)):
        short, long = current[i-1:i+1]
        slope = (long-short)*100 if short is not None and long is not None else None
        value = "—" if slope is None else f"{slope:.1f} bp"
        move, meaning, color = "20D 待核", "20日变化待核", "#78716C"
        if slope is not None and changes[i-1] is not None and changes[i] is not None:
            diff = round(changes[i] - changes[i-1], 1)
            if diff:
                move = f"20D {diff:+.1f} {'陡' if diff > 0 else '平'}"
                meaning = f"20日{'变陡' if diff > 0 else '变平'} {abs(diff):.1f} bp"
                color = "#9A5B13" if diff > 0 else "#147A53"
            else:
                move, meaning = "20D 持平", "20日持平"
        plot.append(f'<div class="rounded-[6px] border border-[#E7E5E0] bg-[#FAF8F5] px-2 py-1.5">'
                    f'<span class="block font-semibold text-[#1C1917]">{labels[i]} − {labels[i-1]}</span>'
                    f'<strong class="block font-semibold text-[#1C1917]">{value}</strong>'
                    f'<span class="block font-medium text-[{color}]" aria-label="{meaning}" title="{meaning}">{move}</span></div>')
    plot.append("</div>")
    return "".join(plot)


def _curve_audit(tenors: list[dict]) -> str:
    if not tenors:
        return ""
    rows = []
    for tenor in tenors:
        ensemble = tenor.get("ensemble_prediction") or {}
        probs = ensemble.get("probabilities") or {}
        valid = {key: _number(probs.get(key)) for key in PROBABILITY_LABELS if _number(probs.get(key)) is not None}
        peak = max(valid, key=valid.get) if valid else None
        leader = f"{peak} {_pct(valid[peak])}" if peak else "—"
        margin = _number(ensemble.get("margin_threshold"))
        advantage = "—" if margin is None else f"{100*margin:g}pp"
        rows.append(f'<tr><th scope="row">{_e(tenor.get("label"))}</th><td>{_e(tenor.get("note") or tenor.get("credit_col"))}</td>'
                    f'<td>{_e(tenor.get("latest_date") or "—")}</td><td>{_e(ensemble.get("display_prediction") or "—")}</td>'
                    f'<td class="number">{_e(leader)}</td><td class="number">{_bp(tenor.get("spread_change_20d_bp"))}</td>'
                    f'<td class="number">{_pct(ensemble.get("prob_threshold"))}</td><td class="number">{advantage}</td></tr>')
    audit = ('<div class="table-scroll"><table><thead><tr><th>期限</th><th>曲线口径</th><th>数据日</th><th>展示方向</th>'
             '<th class="number">最高概率</th><th class="number">利差20日变动</th><th class="number">严格概率门槛</th>'
             f'<th class="number">相对震荡优势</th></tr></thead><tbody>{"".join(rows)}</tbody></table></div>')
    series = [{str(p["date"]): p.get("value") for p in tenor.get("yield_points") or [] if isinstance(p, dict) and p.get("date")}
              for tenor in tenors]
    dates = sorted(set().union(*series))
    if dates:
        headers = "".join(f'<th class="number">{_e(tenor.get("label"))}</th>' for tenor in tenors)
        history = []
        for day in dates:
            values = "".join(f'<td class="number">{_yield(curve.get(day))}</td>' for curve in series)
            history.append(f'<tr><th scope="row">{_e(day)}</th>{values}</tr>')
        audit += ('<h3>近20个交易日信用收益率</h3><div class="table-scroll"><table>'
                  f'<thead><tr><th>估值日</th>{headers}</tr></thead><tbody>{"".join(history)}</tbody></table></div>')
    return audit


def _issued_record(report: dict) -> str:
    """A bounded print summary of the same real receipts as the full edition comparison."""
    history = report.get("forecast_comparison_history")
    if not history:
        return '<p class="issued-record">已到期方向记录待提供</p>'
    comparable = report.get("forecast_comparison_comparable_history") or {}
    latest = report.get("forecast_comparison_latest_issues") or []

    def direction(record):
        n = record.get("direction_n", 0)
        if n:
            hits = record["direction_hits"]
            return f"{hits}/{n}（{hits/n:.1%}）"
        return "均持平" if record.get("class_n") else "—"

    rows = []
    for key, group in report["forecast_groups"].items():
        stats = history[key]
        shared = comparable.get(key, {})
        n = stats.get("class_n", 0)
        classes = f"{stats['class_hits']}/{n}" if n else "—"
        brier = f"{stats['brier']:.4f}" if n else "—"
        latest_rows = [issue["groups"][key] for issue in latest if key in issue["groups"]]
        recent = {field: sum(item.get(field, 0) for item in latest_rows)
                  for field in ("direction_n", "direction_hits", "class_n")}
        values = (direction(stats), classes, brier, direction(shared), direction(recent))
        rows.append(f'<tr><th scope="row">{_e(group["display_name"])}</th>'
                    + "".join(f"<td>{value}</td>" for value in values) + "</tr>")
    recent_label = f"最近到期（{_e(latest[-1]['signal_date'])}期）" if latest else "最近到期"
    return ('<section class="issued-record"><table><caption>实发到期成绩</caption>'
            '<thead><tr><th>模型组</th><th>累计方向</th><th>三类命中</th><th>Brier</th>'
            f'<th>共同实发方向</th><th>{recent_label}</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></section>")


def write_institutional_daily_html(
    report: dict,
    path: str | Path,
    summary: dict,
    divergence_text: str,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    edition, family = _report_identity(report)
    members = _valid_predictions(report)
    first = members[0]["result"] if members else {}
    valuation = report.get("valuation_date") or first.get("prediction_date") or report.get("data_end") or "—"
    issue = report.get("signal_date") or report.get("run_date") or "—"
    end = report.get("evaluation_end_date") or "—"
    if report.get("feature_spec_version") == PREVIOUS_CLOSE_SPEC:
        window = previous_close_window_text(report)
    else:
        window = f"预测未来 {first.get('horizon_days') or '—'} 个交易日 · 数据截至 {valuation}"
    tenors = (report.get("market_snapshot") or {}).get("tenors") or []
    by_label = {t.get("label"): t for t in tenors}
    # A missing or stale close cannot supply a point on the V-date cross-section.
    curve_terms = []
    for label in ("3年", "5年", "10年", "20年"):
        tenor = by_label.get(label, {})
        if tenor.get("latest_date") and valuation != "—" and tenor["latest_date"] != valuation:
            tenor = {}
        curve_terms.append({"label": label, **tenor})
    h5, cutoffs = _h5_digest(report, tenors)
    governance = report.get("model_governance") or {}
    drift = governance.get("data_drift") or {}
    drift_status, drift_detail = _drift_digest(governance)
    retrain = governance.get("retrain_decision") or {}
    action = {"建议启动 challenger 重训": "建议启动候选重训，先旁路观察",
              "观察并准备重训": "主模型继续运行，准备候选重训"}.get(retrain.get("status"))
    action = action or retrain.get("action") or retrain.get("status") or "暂无治理建议"
    threshold_caption, threshold_note = _threshold_caption(tenors)
    probabilities = summary.get("avg_probabilities") or {}
    probability_note = " · ".join(f"{label} {_pct(probabilities.get(label))}" for label in PROBABILITY_LABELS)
    shape = report.get("features_shape") or []
    columns = shape[1] if len(shape) > 1 else "—"
    notes = []
    for key in ("performance", "prediction_drift", "historical_replay", "historical_replay_robustness"):
        plain = (governance.get(key) or {}).get("plain")
        if plain:
            notes.append(f"<p>{_e(plain)}</p>")
    shadow_notes = []
    for row in (report.get("selective_shadow") or {}).get("rows") or []:
        flight = row.get("flight") or {}
        reasons = row.get("reasons") or []
        if flight or len(reasons) > 2:
            shadow_notes.append("<tr>" + "".join(f"<td>{_e(value)}</td>" for value in (
                _SHADOW_TENORS[row["tenor"]], flight.get("signal_date") or "—",
                flight.get("valuation_date") or "—", flight.get("evaluation_end_date") or "—", "、".join(reasons) or "—",
            )) + "</tr>")
    if shadow_notes:
        notes.append('<table><thead><tr><th>期限</th><th>原发报日</th><th>起点</th><th>到期</th><th>拦截原因</th>'
                     f'</tr></thead><tbody>{"".join(shadow_notes)}</tbody></table>')
    audit_details = f"""
      <section class="audit-review pt-4 border-t border-[#E7E5E0] text-[12px] text-[#44403C] leading-relaxed">
        <h3 class="text-[14px] font-bold text-[#1C1917] mb-3">复盘明细</h3>
        {_reflection_table(report)}
        <p>{_e(window)} · 输入表列数（含日期）{_e(columns)} · 历史数据 {_e(report.get("data_start") or "—")} 至 {_e(report.get("data_end") or "—")}</p>
        <p>{_e(summary.get("title") or "暂无综合判断")} · {_e(summary.get("strength") or "—")} · {_e(probability_note) if members else "暂无概率数据"}</p>
        <p>{_e(summary.get("plain") or "")}</p>{"".join(notes)}
        {_curve_audit(tenors)}
      </section>"""
    # Keep the archived audit tables on the reference's table styles as well.
    audit_details = audit_details.replace("<table>", '<table class="swiss-table appendix-table">')
    def short_date(value):
        return value[5:] if len(value) == 10 and value[:4] == str(issue)[:4] else value

    grouped = bool(report.get("forecast_groups"))
    full_comparison = comparison_section([report]) if grouped else ""
    html_text = _REPORT_TEMPLATE.substitute(
        issued_record=_issued_record(report) if grouped else "",
        issued_comparison=f'<div class="issued-comparison">{full_comparison}</div>' if grouped else "",
        issue=_e(issue), edition=_e(edition), valuation_short=_e(short_date(valuation)), end_short=_e(short_date(end)),
        report_css=REPORT_CSS, utilities=_TAILWIND_CSS, strict_sections=_strict_overview(report),
        shadow_section=selective_shadow_section(report), driver_chart=_driver_bars(curve_terms),
        curve_section=_curve_section(curve_terms), cutoffs=_e(cutoffs), h5=_e(h5), h1=_e(_h1_digest(report)),
        drift_status=_e(drift_status), drift_detail=_e(drift_detail), action=_e(action), member_count=len(members),
        family=_e(family), divergence=_e(divergence_text), model_table=_model_table(report),
        drift_count=len(drift.get("top_features") or []), drift_rows=_drift_rows(drift.get("top_features") or []),
        strict_limits=_e(threshold_caption if threshold_note == "各期限门槛见附录" else
                         "方向概率与相对震荡优势门槛 " + threshold_note), audit_details=audit_details,
    )
    path.write_text(html_text, encoding="utf-8", newline="\n")
