from typing import Dict, Any

from langchain_core.messages import AIMessage

from langchain_core.callbacks import UsageMetadataCallbackHandler


class ChainExecutor:
    """
    A utility class that executes LangChain chains and captures their usage statistics.

    This class provides a standardized way to execute chains and capture relevant
    metrics such as token usage and cost.
    """

    def __init__(self, expense: dict[str, int]):
        self.expense = expense

    def response_parser(self, chain_response):

        if isinstance(chain_response, dict) and "raw" in chain_response:
            ai_message = chain_response["raw"]
            result = chain_response.get("parsed")
        else:
            ai_message = chain_response
            result = chain_response

        if isinstance(ai_message, AIMessage) and ai_message.usage_metadata:
            usage = ai_message.usage_metadata
            self.expense["input_tokens"] += usage.get("input_tokens", 0)
            self.expense["output_tokens"] += usage.get("output_tokens", 0)
            self.expense["total_tokens"] += usage.get("total_tokens", 0)

        return result

    # @staticmethod
    def execute_chain(self, chain: Any, **kwargs: Any) -> Dict[str, Any]:
        """
        Execute a LangChain chain with the given arguments and collect usage statistics.

        This method:
        1. Validates that a chain is provided
        2. Executes the chain with the provided keyword arguments
        3. Extracts usage metadata (tokens and cost)
        4. Returns both the chain response and the usage statistics

        Args:
            chain (Any): The LangChain chain to execute
            **kwargs (Any): Keyword arguments to pass to the chain

        Returns:
            Dict[str, Any]: A dictionary containing:
                - chain_response: The raw response from the chain
                - input_tokens: Number of input tokens used
                - output_tokens: Number of output tokens generated
                - total_tokens: Total token usage

        Raises:
            ValueError: If no chain is provided
        """

        if not chain:
            raise ValueError("Chain is not provided")

        chain_response = chain.invoke(input=kwargs)

        result = self.response_parser(chain_response)

        return {
            "chain_response": result,
            "expense": self.expense
        }

    def execute_batch(self, batch_data: Any, chain: Any) -> Dict[str, Any]:
        """
        Execute a LangChain chain in batch mode and collect usage statistics.
        """

        if not chain:
            raise ValueError("Chain is not provided")

        # abatch returns a LIST of AIMessage objects
        chain_response = chain.batch(inputs=batch_data)
        result = []

        # Iterate because batch result is a list
        for msg in chain_response:
            response = self.response_parser(msg)
            result.append(response)

        return {
            "chain_response": result,
            "expense": self.expense
        }