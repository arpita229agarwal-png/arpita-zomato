Design a dark-theme web app called "Dine AI": an AI-powered restaurant recommender for Bangalore. The user enters their preferences, and an AI ranks the best-matching restaurants and explains why each one fits. Desktop-first (1440px), responsive down to mobile (390px).

VISUAL STYLE
- Dark, warm and appetising, not cold "tech" dark. Background #0F0F12, surfaces/cards #18181D, raised elements #22222A, borders #2E2E36 (1px).
- Primary accent: warm tomato red #E23744 for the main button, active states and the rank badges. Secondary accent: amber #F5A524 for star ratings. Success green #22C55E for "Exact match", muted violet #8B5CF6 for "AI" tags.
- Text: primary #F4F4F5, secondary #A1A1AA, muted #71717A. WCAG AA contrast throughout.
- Typography: "Inter" for UI, "Plus Jakarta Sans" semibold for headings. Generous line height.
- 12px corner radius on cards, 8px on inputs and chips. Soft shadows, a faint red glow on the primary button on hover. No gradients on text; one subtle radial red glow behind the hero.
- Icons: outlined, 1.5px stroke (Lucide style).

SCREEN 1: SEARCH (landing)
- Top nav: logo "Dine AI" with a small fork-and-sparkle icon on the left; a small chip on the right reading "📍 Bangalore".
- Hero: heading "Find your next favourite place to eat", subheading "Tell us what you're craving. Our AI picks and explains the best matches."
- A preferences card in the centre (max width ~760px) with:
  1. Location: search input with autocomplete dropdown of Bangalore neighbourhoods (e.g. Indiranagar, Koramangala, HSR, BTM, Whitefield, Jayanagar). Below it, quick-pick chips for popular areas.
  2. Budget for two: 3-option segmented control: "Low · under ₹500", "Medium · ₹500–1,500", "High · ₹1,500+". Optional (can be cleared).
  3. Cuisines: multi-select chip input with autocomplete (North Indian, South Indian, Chinese, Italian, Cafe, Biryani, Continental, Desserts…). Max 10; show "3/10".
  4. Minimum rating: slider 0–5 in 0.5 steps with a star icon and the live value ("4.0+").
  5. Anything else? Textarea, placeholder "e.g. family-friendly, quick service, rooftop seating", with a "0/300" counter.
  6. Number of results: small stepper 1–10, default 5.
  - Full-width primary button "Get recommendations" with a sparkle icon.
- Under the card, three small feature tiles: "Real Zomato data", "AI-ranked", "Explained picks".

SCREEN 2: RESULTS
- Left sticky sidebar (300px) with a compact, editable version of the preferences form and an "Update" button. On mobile it collapses into a "Filters" bottom sheet.
- Main column header: "Top 5 picks in Indiranagar" plus a row of removable filter chips showing the active filters (₹ Medium, North Indian, 4.0+ ★).
- Notes banner (info style, dismissible) for auto-corrections, e.g. 'Showing results for Indiranagar (you typed "Indranagar").'
- Relaxation banner (amber warning style) when filters were loosened, e.g. "Not enough exact matches, so we relaxed your rating filter."
- AI summary card: violet "AI summary" tag, 2–3 sentences summarising the picks.
- Ranked recommendation cards, stacked vertically. Each card contains:
  - A large rank badge (#1, #2…) in red on the left.
  - Restaurant name (heading), restaurant type ("Casual Dining"), and the neighbourhood with a pin icon; the full address in muted small text.
  - Cuisine chips.
  - Stats row: amber star rating "4.5" with "(2,340 votes)", cost "₹1,200 for two", and a "New" badge when the restaurant has no rating yet (show "Not rated yet" instead of stars).
  - "Why it fits" section: the AI-written explanation paragraph (2–3 lines), with a small violet "AI" tag; when the explanation is templated instead, a grey "Standard" tag.
  - Match highlights as small checkmark chips ("Within budget", "Rated 4.5", "Family-friendly").
  - Status chip on the top right: green "Exact match" or amber "Close match".
- Footer meta line in muted text: "Ranked by AI from 48 matches · 1.8s".

STATES (design each)
- Loading: skeleton cards with a shimmer, plus the line "Our AI is tasting the options…".
- Empty: illustration of an empty plate, "No restaurants match all your filters", and buttons "Lower minimum rating" / "Widen budget".
- Validation error: inline red helper text under the field with clickable "Did you mean" suggestion chips, e.g. 'We only cover Bangalore, not "Delhi". Try Indiranagar, Koramangala or HSR.'
- AI unavailable: a subtle amber banner "AI ranking is unavailable right now. Showing best matches by rating." Results are still shown with "Standard" explanation tags.
- Service error: centred card with a retry button.

COMPONENTS TO KEEP CONSISTENT
Buttons (primary, secondary, ghost), inputs, chips (filter, suggestion, highlight), segmented control, slider, banners (info, warning, error), tags (AI, Standard, Exact match, Close match, New), recommendation card, skeleton card.

Tone of copy: friendly, short, food-themed but not cheesy. Currency is Indian rupees (₹).
