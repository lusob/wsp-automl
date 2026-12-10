# Ozone-exceedance circuit (10 -> 9 relu -> 2)

The model is a hand-set linear risk score S, with a strong-wind penalty that only switches on above 22 km/h.
logit_high − logit_ok = 1.2 · S, and both biases are 0.

S = (ozone_today − 110)/40 + (temp_tomorrow − 25)/6 + (solar_tomorrow − 18)/8 − (cloud_tomorrow − 60)/40 − relu(wind_tomorrow − 22)/3

Hidden units:
- u0/u1: today's max ozone above/below 110 µg/m³. This is persistence: a polluted air mass tends to stay polluted the next day.
- u2/u3: tomorrow's max temperature above/below 25 °C. Heat speeds up photochemical ozone production.
- u4/u5: tomorrow's solar radiation above/below 18 MJ/m². UV drives NO2 photolysis.
- u6/u7: tomorrow's cloud cover above/below 60 %. Cloud blocks UV, so more cloud lowers the risk.
- u8: hinge on wind above 22 km/h. Only strong wind ventilates and dilutes ozone.
Each above/below pair is a relu pass-through: the output reads it as (+above − below), which gives a linear term centred on the threshold.

Each term is scaled so that a "typical meaningful change" adds about 1 unit of evidence: +40 µg/m³ ozone, +6 °C,
+8 MJ/m², −40 % cloud, or +3 km/h wind above 22.

In-sample result: 29/32 correct (0.906). The 3 misses are atypical: high ozone on a cloudy, humid November day;
ozone staying low despite a hot, sunny forecast; and a 144 µg/m³ day that cleared under 95 % cloud. I left them
unfit on purpose to avoid overfitting.
