"""
HuggingFace Hub authentication and repository management utilities.
"""

from __future__ import annotations

import logging

from huggingface_hub import create_repo, get_full_repo_name, repo_exists, whoami

logger = logging.getLogger(__name__)


def check_hf_auth() -> None:
    """Verify the user is authenticated with a write-capable HuggingFace token.

    Raises:
        ValueError: If not authenticated or if the token lacks write permissions.
    """
    try:
        user_info = whoami()
        username = user_info.get("name", "Unknown")
        logger.info("Authenticated as: %s", username)

        auth = user_info.get("auth", {})
        if auth.get("type") == "access_token":
            role = auth.get("accessToken", {}).get("role")
            if role != "write":
                raise ValueError(
                    "Active token is NOT a write token. "
                    "Set HF_TOKEN environment variable to a write token."
                )
    except ValueError:
        raise
    except Exception as e:
        raise ValueError(
            "Not logged in to HuggingFace. "
            "Set HF_TOKEN environment variable to a write token."
        ) from e


def resolve_repo_id(output_dataset_name: str) -> str:
    """Resolve a dataset name into a full HuggingFace repository ID.

    Handles cases where the organization prefix is omitted by using the
    authenticated user's namespace.

    Args:
        output_dataset_name: Dataset name, optionally prefixed with org/username.

    Returns:
        Full repository ID (e.g., 'username/dataset-name').
    """
    try:
        org, model_id = None, output_dataset_name
        if "/" in output_dataset_name:
            org, model_id = output_dataset_name.split("/", 1)
        return get_full_repo_name(model_id=model_id, organization=org)
    except Exception:
        return output_dataset_name


def ensure_repo_exists(repo_id: str, private: bool = True) -> None:
    """Create a HuggingFace dataset repository if it doesn't already exist.

    Args:
        repo_id: Full repository ID (e.g., 'username/dataset-name').
        private: Whether the repository should be private.
    """
    try:
        if not repo_exists(repo_id, repo_type="dataset"):
            create_repo(
                repo_id=repo_id,
                repo_type="dataset",
                private=private,
                exist_ok=False,
            )
            logger.info("Created HF dataset repo: %s", repo_id)
        else:
            logger.info("HF dataset repo already exists: %s", repo_id)
    except Exception as e:
        logger.warning("Failed to ensure HF dataset repo '%s' exists: %s", repo_id, e)
