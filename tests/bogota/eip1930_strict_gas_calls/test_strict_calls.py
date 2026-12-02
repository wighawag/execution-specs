"""
Test the strict CALL variants of EIP-1930.

A strict call forwards exactly the requested gas or halts the calling
frame. Each scenario runs the strict caller under an outer contract that
grants it an exact amount of gas, so the gas left at the strict call is
known, and records whether the caller completed.
"""

from typing import Dict

import pytest
from execution_testing import (
    Account,
    Address,
    Alloc,
    Fork,
    Frame,
    Op,
    StateTestFiller,
    Transaction,
)

from .spec import min_forward, ref_spec_1930

REFERENCE_SPEC_GIT_PATH = ref_spec_1930.git_path
REFERENCE_SPEC_VERSION = ref_spec_1930.version

pytestmark = pytest.mark.valid_from("Bogota")

REQUESTED_GAS = 100_000
NONCE_SLOT = 0
READING_SLOT = 1
RESULT_SLOT = 2
SENTINEL = 0xDEAD


def strict_opcode(name: str) -> Op:
    """Return the strict variant or the counterpart for a name."""
    mapping: Dict[str, Op] = {
        "STRICTCALL": Op.STRICTCALL,
        "STRICTDELEGATECALL": Op.STRICTDELEGATECALL,
        "STRICTSTATICCALL": Op.STRICTSTATICCALL,
        "CALL": Op.CALL,
        "DELEGATECALL": Op.DELEGATECALL,
        "STATICCALL": Op.STATICCALL,
    }
    return mapping[name]


def outer_contract(pre: Alloc, caller: Address, caller_gas: int) -> Address:
    """Deploy a contract that calls `caller` with exactly `caller_gas`."""
    return pre.deploy_contract(
        code=Op.SSTORE(0, Op.CALL(gas=caller_gas, address=caller)),
        storage={0: SENTINEL},
    )


@pytest.mark.parametrize(
    "opcode_name",
    ["STRICTCALL", "STRICTDELEGATECALL", "STRICTSTATICCALL"],
)
@pytest.mark.parametrize("strict", [True, False], ids=["strict", "plain"])
@pytest.mark.parametrize("shortfall", [0, 1], ids=["exact", "one_short"])
def test_forwarding_boundary(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    opcode_name: str,
    strict: bool,
    shortfall: int,
) -> None:
    """
    Test that a strict call forwards the requested gas exactly at the
    boundary and halts the calling frame one gas below it, rolling back
    a nonce written before the call, while the counterpart forwards less.
    """
    name = opcode_name if strict else opcode_name.replace("STRICT", "")
    opcode = strict_opcode(name)

    # The callee reports the gas it was entered with.
    callee = pre.deploy_contract(code=Op.MSTORE(0, Op.GAS) + Op.RETURN(0, 32))

    bump_nonce = Op.SSTORE(
        NONCE_SLOT,
        2,
        key_warm=False,
        original_value=1,
        current_value=1,
        new_value=2,
    )
    strict_call = opcode(
        gas=REQUESTED_GAS,
        address=callee,
        ret_offset=0,
        ret_size=32,
        address_warm=False,
        new_memory_size=32,
    )
    caller_code = (
        bump_nonce
        + Op.SSTORE(RESULT_SLOT, strict_call)
        + Op.SSTORE(READING_SLOT, Op.MLOAD(0))
    )

    # Everything charged before the child's grant: the nonce write, the
    # call's arguments and the call's own charges.
    prefix_cost = (bump_nonce + strict_call).gas_cost(fork)
    gas_at_call = min_forward(REQUESTED_GAS) - shortfall
    caller_gas = prefix_cost + gas_at_call
    caller = pre.deploy_contract(
        code=caller_code,
        storage={NONCE_SLOT: 1, READING_SLOT: SENTINEL, RESULT_SLOT: SENTINEL},
    )
    outer = outer_contract(pre, caller, caller_gas)

    forwarded = min(REQUESTED_GAS, gas_at_call - gas_at_call // 64)
    gas_reading = forwarded - Op.GAS.gas_cost(fork)
    if strict and shortfall:
        # Halt: the caller's frame and its nonce write are rolled back.
        outer_result = 0
        caller_storage = {
            NONCE_SLOT: 1,
            READING_SLOT: SENTINEL,
            RESULT_SLOT: SENTINEL,
        }
    else:
        # The callee ran; the counterpart forwarded one gas less.
        outer_result = 1
        caller_storage = {
            NONCE_SLOT: 2,
            READING_SLOT: gas_reading,
            RESULT_SLOT: 1,
        }

    tx = Transaction(to=outer, sender=pre.fund_eoa(), gas_limit=2_000_000)
    post = {
        outer: Account(storage={0: outer_result}),
        caller: Account(storage=caller_storage),
    }
    state_test(pre=pre, post=post, tx=tx)


@pytest.mark.parametrize(
    "funding", ["gas_left", "reservoir"], ids=["spill", "reservoir"]
)
@pytest.mark.parametrize("shortfall", [0, 1], ids=["exact", "one_short"])
def test_account_creation_boundary(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    funding: str,
    shortfall: int,
) -> None:
    """
    Test that the account-creation state gas of a value-bearing
    STRICTCALL is charged before the strict check: from `gas_left` when
    the reservoir is empty, and from the reservoir otherwise.
    """
    recipient = pre.fund_eoa(amount=0)
    strict_call = Op.STRICTCALL(
        gas=REQUESTED_GAS,
        address=recipient,
        value=1,
        address_warm=False,
        value_transfer=True,
        account_new=True,
    )
    if funding == "gas_left":
        prefix_cost = strict_call.gas_cost(fork)
        reservoir = 0
    elif funding == "reservoir":
        prefix_cost = strict_call.execution_cost(fork)
        reservoir = strict_call.state_cost(fork)
    else:
        raise ValueError(funding)

    caller_gas = prefix_cost + min_forward(REQUESTED_GAS) - shortfall
    caller = pre.deploy_contract(
        code=Op.SSTORE(RESULT_SLOT, strict_call),
        storage={RESULT_SLOT: SENTINEL},
        balance=1,
    )
    outer = outer_contract(pre, caller, caller_gas)

    if shortfall:
        post = {
            outer: Account(storage={0: 0}),
            caller: Account(storage={RESULT_SLOT: SENTINEL}, balance=1),
            recipient: Account.NONEXISTENT,
        }
    else:
        post = {
            outer: Account(storage={0: 1}),
            caller: Account(storage={RESULT_SLOT: 1}, balance=0),
            recipient: Account(balance=1),
        }
    tx = Transaction(
        to=outer, sender=pre.fund_eoa(), state_gas_reservoir=reservoir
    )
    state_test(pre=pre, post=post, tx=tx)


@pytest.mark.parametrize("strict", [True, False], ids=["strict", "plain"])
def test_insufficient_balance(
    state_test: StateTestFiller,
    pre: Alloc,
    strict: bool,
) -> None:
    """
    Test that STRICTCALL halts the calling frame when the caller cannot
    cover the value, where CALL aborts the call and returns zero.
    """
    callee = pre.deploy_contract(code=Op.STOP)
    opcode = Op.STRICTCALL if strict else Op.CALL
    caller = pre.deploy_contract(
        code=Op.SSTORE(
            RESULT_SLOT,
            opcode(gas=REQUESTED_GAS, address=callee, value=1),
        ),
        storage={RESULT_SLOT: SENTINEL},
        balance=0,
    )
    outer = pre.deploy_contract(
        code=Op.SSTORE(0, Op.CALL(gas=Op.GAS, address=caller)),
        storage={0: SENTINEL},
    )
    if strict:
        post = {
            outer: Account(storage={0: 0}),
            caller: Account(storage={RESULT_SLOT: SENTINEL}),
        }
    else:
        post = {
            outer: Account(storage={0: 1}),
            caller: Account(storage={RESULT_SLOT: 0}),
        }
    tx = Transaction(to=outer, sender=pre.fund_eoa())
    state_test(pre=pre, post=post, tx=tx)


@pytest.mark.parametrize(
    "opcode_name",
    ["STRICTCALL", "STRICTDELEGATECALL", "STRICTSTATICCALL"],
)
def test_callee_failure_is_reported(
    state_test: StateTestFiller,
    pre: Alloc,
    opcode_name: str,
) -> None:
    """
    Test that a callee which reverts with its full grant makes the strict
    call return zero while the calling frame continues.
    """
    callee = pre.deploy_contract(code=Op.REVERT(0, 0))
    caller = pre.deploy_contract(
        code=Op.SSTORE(
            RESULT_SLOT,
            strict_opcode(opcode_name)(gas=REQUESTED_GAS, address=callee),
        )
        + Op.SSTORE(NONCE_SLOT, 2),
        storage={RESULT_SLOT: SENTINEL, NONCE_SLOT: 1},
    )
    outer = pre.deploy_contract(
        code=Op.SSTORE(0, Op.CALL(gas=Op.GAS, address=caller)),
        storage={0: SENTINEL},
    )
    post = {
        outer: Account(storage={0: 1}),
        caller: Account(storage={RESULT_SLOT: 0, NONCE_SLOT: 2}),
    }
    tx = Transaction(to=outer, sender=pre.fund_eoa())
    state_test(pre=pre, post=post, tx=tx)


@pytest.mark.parametrize(
    "opcode_name",
    ["STRICTCALL", "STRICTDELEGATECALL", "STRICTSTATICCALL"],
)
def test_all_gas_request_halts(
    state_test: StateTestFiller,
    pre: Alloc,
    opcode_name: str,
) -> None:
    """
    Test that requesting all remaining gas (`GAS`) always halts, since
    the 63/64 rule withholds part of it.
    """
    callee = pre.deploy_contract(code=Op.STOP)
    caller = pre.deploy_contract(
        code=Op.SSTORE(
            RESULT_SLOT,
            strict_opcode(opcode_name)(gas=Op.GAS, address=callee),
        ),
        storage={RESULT_SLOT: SENTINEL},
    )
    outer = pre.deploy_contract(
        code=Op.SSTORE(0, Op.CALL(gas=Op.GAS, address=caller)),
        storage={0: SENTINEL},
    )
    post = {
        outer: Account(storage={0: 0}),
        caller: Account(storage={RESULT_SLOT: SENTINEL}),
    }
    tx = Transaction(to=outer, sender=pre.fund_eoa())
    state_test(pre=pre, post=post, tx=tx)


FRAME_EXECUTION_BUDGET = 1_000_000


@pytest.mark.parametrize(
    "opcode_name",
    ["STRICTCALL", "STRICTDELEGATECALL", "CALL", "DELEGATECALL"],
)
@pytest.mark.parametrize("shortfall", [0, 1], ids=["exact", "one_short"])
def test_frame_state_pool_requirement(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    opcode_name: str,
    shortfall: int,
) -> None:
    """
    Test that, in a frame transaction, a strict call whose state
    requirement exceeds the frame's state gas pool halts the calling
    frame, where the counterpart lets the callee run and fail on its
    first state charge.
    """
    callee_code = Op.SSTORE(0, 1, original_value=0, new_value=1)
    callee = pre.deploy_contract(code=callee_code)
    state_requirement = callee_code.state_cost(fork)
    opcode = strict_opcode(opcode_name)
    strict = opcode_name.startswith("STRICT")
    if strict:
        call = opcode(
            gas=REQUESTED_GAS, state_gas=state_requirement, address=callee
        )
    else:
        call = opcode(gas=REQUESTED_GAS, address=callee)

    # Both result slots start non-zero, so recording a result creates no
    # state and the callee's write is the only state charge in the frame.
    caller = pre.deploy_contract(
        code=Op.SSTORE(RESULT_SLOT, call),
        storage={RESULT_SLOT: SENTINEL},
    )
    outer = pre.deploy_contract(
        code=Op.SSTORE(0, Op.CALL(gas=Op.GAS, address=caller)),
        storage={0: SENTINEL},
    )
    # With DELEGATECALL the callee's write lands in the caller's storage.
    written = caller if "DELEGATECALL" in opcode_name else callee

    pool = state_requirement - shortfall
    if not shortfall:
        outer_result, caller_result, written_value = 1, 1, 1
    elif strict:
        # The strict caller halts: its frame is rolled back.
        outer_result, caller_result, written_value = 0, SENTINEL, 0
    else:
        # The callee got its full execution gas but halted on the state
        # charge, and the caller records a failure that is not its own.
        outer_result, caller_result, written_value = 1, 0, 0

    caller_storage = {RESULT_SLOT: caller_result}
    post = {outer: Account(storage={0: outer_result})}
    if written == caller:
        caller_storage[0] = written_value
    else:
        post[callee] = Account(storage={0: written_value})
    post[caller] = Account(storage=caller_storage)

    tx = Transaction(
        sender=pre.fund_eoa(),
        frames=[
            Frame.verify(),
            Frame.default(
                target=outer,
                gas_limit=FRAME_EXECUTION_BUDGET,
                state_gas_limit=pool,
                pin_gas=False,
                state_gas_used=pool if not shortfall else 0,
            ),
        ],
    ).resolve_frames(fork, pin_total_gas=False)
    state_test(pre=pre, post=post, tx=tx)


@pytest.mark.parametrize("opcode_name", ["STRICTCALL", "STRICTDELEGATECALL"])
def test_state_requirement_ignored_outside_frame_tx(
    state_test: StateTestFiller,
    pre: Alloc,
    opcode_name: str,
) -> None:
    """
    Test that the state requirement is not checked outside a frame
    transaction, where state charges spill into the execution gas the
    strict call already guarantees.
    """
    callee = pre.deploy_contract(code=Op.STOP)
    caller = pre.deploy_contract(
        code=Op.SSTORE(
            RESULT_SLOT,
            strict_opcode(opcode_name)(
                gas=REQUESTED_GAS, state_gas=2**255, address=callee
            ),
        ),
        storage={RESULT_SLOT: SENTINEL},
    )
    tx = Transaction(to=caller, sender=pre.fund_eoa(), gas_limit=1_000_000)
    state_test(
        pre=pre, post={caller: Account(storage={RESULT_SLOT: 1})}, tx=tx
    )


@pytest.mark.parametrize("shortfall", [0, 1], ids=["exact", "one_short"])
def test_frame_state_requirement_after_account_creation(
    state_test: StateTestFiller,
    pre: Alloc,
    fork: Fork,
    shortfall: int,
) -> None:
    """
    Test that the state requirement is checked against the frame's state
    gas pool after the call's own account-creation charge.
    """
    state_requirement = 1_000
    recipient = pre.fund_eoa(amount=0)
    strict_call = Op.STRICTCALL(
        gas=REQUESTED_GAS,
        state_gas=state_requirement,
        address=recipient,
        value=1,
        value_transfer=True,
        account_new=True,
    )
    caller = pre.deploy_contract(
        code=Op.SSTORE(RESULT_SLOT, strict_call),
        storage={RESULT_SLOT: SENTINEL},
        balance=1,
    )
    outer = pre.deploy_contract(
        code=Op.SSTORE(0, Op.CALL(gas=Op.GAS, address=caller)),
        storage={0: SENTINEL},
    )
    account_creation = strict_call.state_cost(fork)
    pool = account_creation + state_requirement - shortfall

    if shortfall:
        post = {
            outer: Account(storage={0: 0}),
            caller: Account(storage={RESULT_SLOT: SENTINEL}, balance=1),
            recipient: Account.NONEXISTENT,
        }
    else:
        post = {
            outer: Account(storage={0: 1}),
            caller: Account(storage={RESULT_SLOT: 1}, balance=0),
            recipient: Account(balance=1),
        }
    tx = Transaction(
        sender=pre.fund_eoa(),
        frames=[
            Frame.verify(),
            Frame.default(
                target=outer,
                gas_limit=FRAME_EXECUTION_BUDGET,
                state_gas_limit=pool,
                pin_gas=False,
                state_gas_used=0 if shortfall else account_creation,
            ),
        ],
    ).resolve_frames(fork, pin_total_gas=False)
    state_test(pre=pre, post=post, tx=tx)
