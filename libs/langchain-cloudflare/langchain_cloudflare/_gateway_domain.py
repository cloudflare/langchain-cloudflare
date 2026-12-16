"""REST calls through an AI Gateway custom domain, such as ``ai.example.com``.

Workers AI models use the domain's ``/workers-ai`` routes, which take the same
request bodies as ``api.cloudflare.com``. Its newer ``/v1`` and ``/run`` routes
answer "Model not found" for ``@cf/`` models.
"""

# MARK: - Imports
import re
from typing import Annotated, Dict, Optional

from pydantic import AfterValidator, SecretStr

_HOSTNAME = re.compile(r"[a-z0-9-]+(\.[a-z0-9-]+)+", re.IGNORECASE)


# MARK: - Validation
def _validate_gateway_domain(value: Optional[str]) -> Optional[str]:
    """Accept a bare hostname only, so tokens are always sent over HTTPS."""
    if value is not None and not _HOSTNAME.fullmatch(value):
        raise ValueError(
            "gateway_domain must be a hostname such as 'ai.example.com', "
            "without a scheme, port or path."
        )
    return value


GatewayDomain = Annotated[Optional[str], AfterValidator(_validate_gateway_domain)]


# MARK: - Requests
def gateway_domain_headers(
    api_token: SecretStr, gateway_token: Optional[SecretStr]
) -> Dict[str, str]:
    """Return the header that authenticates to the gateway itself.

    The gateway removes the token it accepts before calling Workers AI, so
    Workers AI needs a different token in ``Authorization``.
    """
    token = gateway_token.get_secret_value() if gateway_token else ""
    if not token or token == api_token.get_secret_value():
        raise ValueError(
            "gateway_domain needs two different tokens: gateway_token with the "
            "AI Gateway Run permission, and api_token with Workers AI access."
        )
    return {"cf-aig-authorization": f"Bearer {token}"}


def workers_ai_url(gateway_domain: str, path: str) -> str:
    """Return a Workers AI route on the custom domain."""
    return f"https://{gateway_domain}/workers-ai/{path}"
