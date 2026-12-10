"""Vetted provider-specific patterns adapted from Gitleaks, MIT.

Source: https://github.com/gitleaks/gitleaks/blob/5f6ec56cfa6f8c67648d863582c7ae2f206d5c1c/config/gitleaks.toml
Only exact prefix-based provider formats are included; entropy and
allowlists are not imported. Runtime never fetches upstream data.

MIT License

Copyright (c) 2019 Zachary Rice

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""

# (upstream rule id, required prefix, regex, secret capture group)
RULES = (
    (
        "age-secret-key",
        "age-secret-key-1",
        "AGE-SECRET-KEY-1[QPZRY9X8GF2TVDW0S3JN54KHCE6MUA7L]{58}",
        0,
    ),
    (
        "databricks-api-token",
        "dapi",
        "\\b(dapi[a-f0-9]{32}(?:-\\d)?)(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    ("doppler-api-token", "dp.pt.", "dp\\.pt\\.(?i)[a-z0-9]{43}", 0),
    ("frameio-api-token", "fio-u-", "fio-u-(?i)[a-z0-9\\-_=]{64}", 0),
    (
        "grafana-cloud-api-token",
        "glc_",
        "(?i)\\b(glc_[A-Za-z0-9+/]{32,400}={0,3})(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    (
        "grafana-service-account-token",
        "glsa_",
        "(?i)\\b(glsa_[A-Za-z0-9]{32}_[A-Fa-f0-9]{8})(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    ("infracost-api-token", "ico-", "\\b(ico-[a-zA-Z0-9]{32})(?:[\\x60'\"\\s;]|\\\\[nr]|$)", 1),
    ("linear-api-key", "lin_api_", "lin_api_(?i)[a-z0-9]{40}", 0),
    (
        "notion-api-token",
        "ntn_",
        "\\b(ntn_[0-9]{11}[A-Za-z0-9]{32}[A-Za-z0-9]{3})(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    (
        "planetscale-api-token",
        "pscale_tkn_",
        "\\b(pscale_tkn_(?i)[\\w=\\.-]{32,64})(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    (
        "planetscale-oauth-token",
        "pscale_oauth_",
        "\\b(pscale_oauth_[\\w=\\.-]{32,64})(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    (
        "planetscale-password",
        "pscale_pw_",
        "(?i)\\b(pscale_pw_(?i)[\\w=\\.-]{32,64})(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    ("prefect-api-token", "pnu_", "\\b(pnu_[a-zA-Z0-9]{36})(?:[\\x60'\"\\s;]|\\\\[nr]|$)", 1),
    ("pulumi-api-token", "pul-", "\\b(pul-[a-f0-9]{40})(?:[\\x60'\"\\s;]|\\\\[nr]|$)", 1),
    (
        "rubygems-api-token",
        "rubygems_",
        "\\b(rubygems_[a-f0-9]{48})(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    ("sentry-user-token", "sntryu_", "\\b(sntryu_[a-f0-9]{64})(?:[\\x60'\"\\s;]|\\\\[nr]|$)", 1),
    (
        "shippo-api-token",
        "shippo_",
        "\\b(shippo_(?:live|test)_[a-fA-F0-9]{40})(?:[\\x60'\"\\s;]|\\\\[nr]|$)",
        1,
    ),
    ("shopify-access-token", "shpat_", "shpat_[a-fA-F0-9]{32}", 0),
    ("shopify-custom-access-token", "shpca_", "shpca_[a-fA-F0-9]{32}", 0),
    ("shopify-private-app-access-token", "shppa_", "shppa_[a-fA-F0-9]{32}", 0),
    ("shopify-shared-secret", "shpss_", "shpss_[a-fA-F0-9]{32}", 0),
)
