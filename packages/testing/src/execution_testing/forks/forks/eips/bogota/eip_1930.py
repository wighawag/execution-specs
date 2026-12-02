"""
EIP-1930: Strict gas semantics for CALL variants.

Add STRICTCALL, STRICTDELEGATECALL and STRICTSTATICCALL, which forward
exactly the requested gas or halt the calling frame.

https://eips.ethereum.org/EIPS/eip-1930
"""

from typing import Callable, Dict, List

from execution_testing.vm import OpcodeBase, Opcodes

from ....base_fork import BaseFork


class EIP1930(BaseFork):
    """EIP-1930 class."""

    @classmethod
    def valid_opcodes(cls) -> List[Opcodes]:
        """Add the strict call variants."""
        return [
            Opcodes.STRICTCALL,
            Opcodes.STRICTDELEGATECALL,
            Opcodes.STRICTSTATICCALL,
        ] + super(EIP1930, cls).valid_opcodes()

    @classmethod
    def opcode_gas_map(
        cls,
    ) -> Dict[OpcodeBase, int | Callable[[OpcodeBase], int]]:
        """Price each strict variant as its counterpart."""
        base_map = super(EIP1930, cls).opcode_gas_map()
        return {
            **base_map,
            Opcodes.STRICTCALL: base_map[Opcodes.CALL],
            Opcodes.STRICTDELEGATECALL: base_map[Opcodes.DELEGATECALL],
            Opcodes.STRICTSTATICCALL: base_map[Opcodes.STATICCALL],
        }

    @classmethod
    def opcode_state_map(
        cls,
    ) -> Dict[OpcodeBase, int | Callable[[OpcodeBase], int]]:
        """Charge STRICTCALL the state gas of CALL."""
        base_map = super(EIP1930, cls).opcode_state_map()
        return {
            **base_map,
            Opcodes.STRICTCALL: base_map[Opcodes.CALL],
        }
