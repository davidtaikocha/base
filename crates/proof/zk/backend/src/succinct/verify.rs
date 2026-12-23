//! Pre-submission verification for downloaded Succinct SP1 proofs.

use std::sync::{Arc, OnceLock};

use alloy_primitives::{Address, B256, hex, keccak256};
use alloy_sol_types::SolValue;
use base_proof_zk_host::ZkProverError;
use base_proof_zk_utils::{boot::BootInfoStruct, types::AggregationOutputs};
use base_prover_service_protocol::{
    ProofResult, SnarkPlonkProofRequest, SnarkPlonkProofResult, ZkProofRequest, ZkProofResult,
    ZkRangeError, ZkVm,
};
use sha2::{Digest, Sha256};
use sp1_sdk::{
    HashableKey, SP1Proof, SP1ProofWithPublicValues, SP1VerifyingKey,
    blocking::{LightProver, Prover as _},
};
use thiserror::Error;

/// Errors raised when a downloaded SP1 proof fails pre-submission verification.
#[derive(Debug, Error)]
pub enum ProofVerificationError {
    /// The downloaded proof variant does not match the requested proving stage.
    #[error("wrong proof stage: expected {expected}, got {actual}")]
    WrongProofStage {
        /// Expected SP1 proof variant name.
        expected: &'static str,
        /// Actual SP1 proof variant name.
        actual: &'static str,
    },
    /// The downloaded receipt unexpectedly carries a TEE-2FA proof.
    #[error("receipt carries a TEE-2FA proof; TEE-prefixed seals are not supported")]
    TeeProofNotSupported,
    /// The downloaded PLONK receipt carries no proof bytes (mock or empty proof).
    #[error("PLONK proof carries no proof bytes")]
    EmptyProof,
    /// The downloaded PLONK receipt carries malformed hex proof bytes.
    #[error("invalid PLONK proof hex: {0}")]
    InvalidProofHex(#[source] hex::FromHexError),
    /// The PLONK receipt's verifier key hash does not match the pinned SP1 PLONK VK.
    #[error("PLONK vkey hash {actual} does not match expected {expected}")]
    PlonkVkeyHashMismatch {
        /// Expected `sha256(PLONK_VK_BYTES)`.
        expected: B256,
        /// Receipt `plonk_vkey_hash`.
        actual: B256,
    },
    /// The proof request range itself is invalid.
    #[error("invalid proof request range: {0}")]
    InvalidRequestRange(#[source] ZkRangeError),
    /// The compressed proof public values could not be decoded into [`BootInfoStruct`].
    #[error("failed to decode range proof public values: {0}")]
    DecodePublicValues(#[source] bincode::error::DecodeError),
    /// The compressed proof public values contained unexpected trailing bytes.
    #[error("range proof public values had trailing bytes: decoded {decoded} of {total} bytes")]
    TrailingPublicValuesBytes {
        /// Number of bytes consumed while decoding [`BootInfoStruct`].
        decoded: usize,
        /// Total length of the public values buffer.
        total: usize,
    },
    /// The SNARK proof public values did not have the expected 32-byte digest length.
    #[error("invalid SNARK journal length: expected {expected} bytes, got {actual}")]
    InvalidJournalLength {
        /// Expected byte length.
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// A required committed journal field was zero.
    #[error("committed journal field `{field}` must not be zero")]
    ZeroJournalField {
        /// Name of the zero field.
        field: &'static str,
    },
    /// The committed start L2 block number did not match the request.
    #[error("committed l2PreBlockNumber {actual} does not match requested start block {expected}")]
    StartBlockMismatch {
        /// Requested start block number.
        expected: u64,
        /// Committed `l2PreBlockNumber`.
        actual: u64,
    },
    /// The committed end L2 block number did not match the request.
    #[error("committed l2BlockNumber {actual} does not match requested end block {expected}")]
    EndBlockMismatch {
        /// Requested inclusive end block number.
        expected: u64,
        /// Committed `l2BlockNumber`.
        actual: u64,
    },
    /// The committed intermediate block interval did not match the request.
    #[error(
        "committed intermediateBlockInterval {actual} does not match requested interval {expected}"
    )]
    IntermediateBlockIntervalMismatch {
        /// Requested intermediate block interval.
        expected: u64,
        /// Committed `intermediateBlockInterval`.
        actual: u64,
    },
    /// The committed L1 head hash did not match the request's pinned L1 head.
    #[error("committed l1Head {actual} does not match requested l1_head {expected}")]
    L1HeadMismatch {
        /// Requested pinned L1 head hash.
        expected: B256,
        /// Committed `l1Head`.
        actual: B256,
    },
    /// The committed rollup config hash did not match the worker's chain rollup config.
    #[error("committed rollupConfigHash {actual} does not match expected {expected}")]
    RollupConfigHashMismatch {
        /// Expected committed `PerChainConfig` hash.
        expected: B256,
        /// Committed `rollupConfigHash`.
        actual: B256,
    },
    /// The requested range and interval would require more intermediate-root bytes than fit in
    /// memory.
    #[error("expected intermediateRoots byte length overflows usize for {root_count} roots")]
    IntermediateRootsLengthOverflow {
        /// Number of expected intermediate roots (`blocks / interval`).
        root_count: u64,
    },
    /// The committed intermediate roots byte length did not match the requested range and interval.
    #[error("committed intermediateRoots length {actual} does not match expected {expected} bytes")]
    IntermediateRootsLengthMismatch {
        /// Expected byte length (`(blocks / interval) * 32`).
        expected: usize,
        /// Actual byte length.
        actual: usize,
    },
    /// The final committed intermediate root did not match `l2PostRoot`.
    #[error("final intermediate root {actual} does not match committed l2PostRoot {expected}")]
    FinalIntermediateRootMismatch {
        /// Committed `l2PostRoot`.
        expected: B256,
        /// Final 32-byte entry of `intermediateRoots`.
        actual: B256,
    },
    /// The SNARK journal digest did not match the expected aggregation digest for the request.
    #[error("committed SNARK journal digest {actual} does not match expected {expected}")]
    JournalDigestMismatch {
        /// Expected `keccak256(AggregationOutputs::abi_encode_packed())`.
        expected: B256,
        /// Committed 32-byte SNARK journal digest.
        actual: B256,
    },
    /// Local SP1 cryptographic proof verification failed.
    #[error("SP1 local proof verification failed: {0}")]
    Sp1Verification(String),
}

/// Verifying keys and committed chain hash required to verify downloaded SP1 proofs.
#[derive(Clone)]
pub struct SuccinctVerificationKeys {
    /// Range program verification key.
    pub range_vk: Arc<SP1VerifyingKey>,
    /// Aggregation program verification key.
    pub aggregation_vk: Arc<SP1VerifyingKey>,
    /// Committed `PerChainConfig` hash expected in range proof `rollupConfigHash` journals.
    pub committed_rollup_config_hash: B256,
}

impl std::fmt::Debug for SuccinctVerificationKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SuccinctVerificationKeys")
            .field("range_vk", &self.range_vk.bytes32())
            .field("aggregation_vk", &self.aggregation_vk.bytes32())
            .field("committed_rollup_config_hash", &self.committed_rollup_config_hash)
            .finish()
    }
}

/// Validates downloaded SP1 proofs against their request before aggregation or submission.
#[derive(Debug, Clone, Copy)]
pub struct SuccinctProofVerifier;

impl SuccinctProofVerifier {
    /// Expected byte length of the aggregation (SNARK) journal digest (`keccak256`).
    pub const SNARK_JOURNAL_DIGEST_LEN: usize = 32;
    /// Maximum byte size allowed when bincode-decoding a compressed range proof's public values.
    ///
    /// Caps untrusted length prefixes (such as `BootInfoStruct::intermediateRoots`) before bincode
    /// allocates memory, preventing a corrupt or hostile receipt from aborting the worker process.
    pub const MAX_RANGE_PUBLIC_VALUES_BYTES: usize = 16 * 1024 * 1024;

    /// Returns a human-readable stage name for an [`SP1Proof`] variant.
    pub const fn proof_stage_name(proof: &SP1Proof) -> &'static str {
        match proof {
            SP1Proof::Core(_) => "Core",
            SP1Proof::Compressed(_) => "Compressed",
            SP1Proof::Plonk(_) => "Plonk",
            SP1Proof::Groth16(_) => "Groth16",
        }
    }

    /// Returns the `sha256` hash of the pinned SP1 PLONK verifying key (`PLONK_VK_BYTES`).
    pub fn expected_plonk_vkey_hash() -> B256 {
        static PLONK_VK_HASH: OnceLock<B256> = OnceLock::new();
        *PLONK_VK_HASH.get_or_init(|| {
            let digest: [u8; 32] = Sha256::digest(*sp1_verifier::PLONK_VK_BYTES).into();
            B256::from(digest)
        })
    }

    /// Computes the 32-byte journal digest that the aggregation program commits for a single
    /// verified range proof, matching `crates/proof/zk/programs/succinct/aggregation/src/main.rs`.
    pub fn expected_aggregation_digest(
        boot_info: &BootInfoStruct,
        range_vk: &SP1VerifyingKey,
        prover_address: Address,
    ) -> B256 {
        let outputs = AggregationOutputs {
            proverAddress: prover_address,
            l1Head: boot_info.l1Head,
            l2PreRoot: boot_info.l2PreRoot,
            startingL2SequenceNumber: boot_info.l2PreBlockNumber,
            l2PostRoot: boot_info.l2PostRoot,
            endingL2SequenceNumber: boot_info.l2BlockNumber,
            intermediateRoots: boot_info.intermediateRoots.clone(),
            rollupConfigHash: boot_info.rollupConfigHash,
            imageHash: B256::from(range_vk.hash_bytes()),
            scheduleId: boot_info.scheduleId,
        };
        keccak256(outputs.abi_encode_packed())
    }

    /// Returns the process-wide blocking [`LightProver`] used for local SP1 proof verification.
    pub fn light_verifier() -> &'static LightProver {
        static LIGHT_VERIFIER: OnceLock<LightProver> = OnceLock::new();
        LIGHT_VERIFIER.get_or_init(LightProver::new)
    }

    /// Validates the stage, encoding, and committed [`BootInfoStruct`] of a compressed (STARK)
    /// range proof against `request` and `expected_rollup_config_hash`.
    pub fn verify_compressed_journal(
        proof: &SP1ProofWithPublicValues,
        request: &ZkProofRequest,
        expected_rollup_config_hash: B256,
    ) -> Result<BootInfoStruct, ProofVerificationError> {
        if proof.tee_proof.is_some() {
            return Err(ProofVerificationError::TeeProofNotSupported);
        }
        if !matches!(proof.proof, SP1Proof::Compressed(_)) {
            return Err(ProofVerificationError::WrongProofStage {
                expected: "Compressed",
                actual: Self::proof_stage_name(&proof.proof),
            });
        }

        let expected_end_block =
            request.validate_range().map_err(ProofVerificationError::InvalidRequestRange)?;

        // SP1 guest `sp1_zkvm::io::commit` encodes public values with bincode v1 (legacy).
        let raw_pv = proof.public_values.as_slice();
        let (boot_info, decoded): (BootInfoStruct, usize) = bincode::serde::decode_from_slice(
            raw_pv,
            bincode::config::legacy().with_limit::<{ Self::MAX_RANGE_PUBLIC_VALUES_BYTES }>(),
        )
        .map_err(ProofVerificationError::DecodePublicValues)?;
        if decoded != raw_pv.len() {
            return Err(ProofVerificationError::TrailingPublicValuesBytes {
                decoded,
                total: raw_pv.len(),
            });
        }

        if boot_info.l2PreBlockNumber != request.start_block_number {
            return Err(ProofVerificationError::StartBlockMismatch {
                expected: request.start_block_number,
                actual: boot_info.l2PreBlockNumber,
            });
        }
        if boot_info.l2BlockNumber != expected_end_block {
            return Err(ProofVerificationError::EndBlockMismatch {
                expected: expected_end_block,
                actual: boot_info.l2BlockNumber,
            });
        }
        if boot_info.intermediateBlockInterval != request.intermediate_block_interval.get() {
            return Err(ProofVerificationError::IntermediateBlockIntervalMismatch {
                expected: request.intermediate_block_interval.get(),
                actual: boot_info.intermediateBlockInterval,
            });
        }

        if boot_info.l1Head == B256::ZERO {
            return Err(ProofVerificationError::ZeroJournalField { field: "l1Head" });
        }
        if let Some(expected_l1_head) = request.l1_head
            && boot_info.l1Head != expected_l1_head
        {
            return Err(ProofVerificationError::L1HeadMismatch {
                expected: expected_l1_head,
                actual: boot_info.l1Head,
            });
        }

        if boot_info.l2PreRoot == B256::ZERO {
            return Err(ProofVerificationError::ZeroJournalField { field: "l2PreRoot" });
        }
        if boot_info.l2PostRoot == B256::ZERO {
            return Err(ProofVerificationError::ZeroJournalField { field: "l2PostRoot" });
        }
        if boot_info.rollupConfigHash == B256::ZERO {
            return Err(ProofVerificationError::ZeroJournalField { field: "rollupConfigHash" });
        }
        if boot_info.rollupConfigHash != expected_rollup_config_hash {
            return Err(ProofVerificationError::RollupConfigHashMismatch {
                expected: expected_rollup_config_hash,
                actual: boot_info.rollupConfigHash,
            });
        }

        let expected_root_count =
            request.number_of_blocks_to_prove / request.intermediate_block_interval;
        let expected_roots_len = usize::try_from(expected_root_count)
            .ok()
            .and_then(|count| count.checked_mul(32))
            .ok_or(ProofVerificationError::IntermediateRootsLengthOverflow {
                root_count: expected_root_count,
            })?;
        if boot_info.intermediateRoots.len() != expected_roots_len {
            return Err(ProofVerificationError::IntermediateRootsLengthMismatch {
                expected: expected_roots_len,
                actual: boot_info.intermediateRoots.len(),
            });
        }

        let final_root = B256::from_slice(&boot_info.intermediateRoots[expected_roots_len - 32..]);
        if final_root != boot_info.l2PostRoot {
            return Err(ProofVerificationError::FinalIntermediateRootMismatch {
                expected: boot_info.l2PostRoot,
                actual: final_root,
            });
        }

        Ok(boot_info)
    }

    /// Validates a compressed (STARK) range proof's journal and runs local SP1 cryptographic
    /// STARK verification against `range_vk`.
    pub fn verify_compressed(
        proof: &SP1ProofWithPublicValues,
        range_vk: &SP1VerifyingKey,
        request: &ZkProofRequest,
        expected_rollup_config_hash: B256,
    ) -> Result<BootInfoStruct, ProofVerificationError> {
        let boot_info =
            Self::verify_compressed_journal(proof, request, expected_rollup_config_hash)?;

        Self::light_verifier()
            .verify(proof, range_vk, None)
            .map_err(|e| ProofVerificationError::Sp1Verification(e.to_string()))?;

        Ok(boot_info)
    }

    /// Runs [`Self::verify_compressed`] on Tokio's blocking thread pool and maps failures into
    /// [`ZkProverError::Verification`].
    pub async fn verify_compressed_async(
        proof: SP1ProofWithPublicValues,
        range_vk: Arc<SP1VerifyingKey>,
        request: ZkProofRequest,
        expected_rollup_config_hash: B256,
        backend_session_id: &str,
    ) -> Result<(SP1ProofWithPublicValues, BootInfoStruct), ZkProverError> {
        let session_id = backend_session_id.to_owned();
        tokio::task::spawn_blocking(move || {
            let boot_info =
                Self::verify_compressed(&proof, &range_vk, &request, expected_rollup_config_hash)?;
            Ok::<_, ProofVerificationError>((proof, boot_info))
        })
        .await
        .map_err(|e| ZkProverError::Verification {
            backend_session_id: session_id.clone(),
            source: Box::new(ProofVerificationError::Sp1Verification(format!(
                "compressed verification task failed to join: {e}"
            ))),
        })?
        .map_err(|e| ZkProverError::Verification {
            backend_session_id: session_id,
            source: Box::new(e),
        })
    }

    /// Validates the stage, encoding, PLONK verifier selector hash, and journal digest of a PLONK
    /// (SNARK) proof against `request` and `expected_digest`.
    pub fn verify_plonk_structure(
        proof: &SP1ProofWithPublicValues,
        request: &SnarkPlonkProofRequest,
        expected_digest: B256,
    ) -> Result<B256, ProofVerificationError> {
        request.proof.validate_range().map_err(ProofVerificationError::InvalidRequestRange)?;

        if proof.tee_proof.is_some() {
            return Err(ProofVerificationError::TeeProofNotSupported);
        }
        let SP1Proof::Plonk(plonk) = &proof.proof else {
            return Err(ProofVerificationError::WrongProofStage {
                expected: "Plonk",
                actual: Self::proof_stage_name(&proof.proof),
            });
        };
        if plonk.encoded_proof.is_empty() {
            return Err(ProofVerificationError::EmptyProof);
        }
        let decoded_proof =
            hex::decode(&plonk.encoded_proof).map_err(ProofVerificationError::InvalidProofHex)?;
        if decoded_proof.is_empty() {
            return Err(ProofVerificationError::EmptyProof);
        }

        let expected_vkey_hash = Self::expected_plonk_vkey_hash();
        let actual_vkey_hash = B256::from(plonk.plonk_vkey_hash);
        if actual_vkey_hash != expected_vkey_hash {
            return Err(ProofVerificationError::PlonkVkeyHashMismatch {
                expected: expected_vkey_hash,
                actual: actual_vkey_hash,
            });
        }

        let raw_pv = proof.public_values.as_slice();
        if raw_pv.len() != Self::SNARK_JOURNAL_DIGEST_LEN {
            return Err(ProofVerificationError::InvalidJournalLength {
                expected: Self::SNARK_JOURNAL_DIGEST_LEN,
                actual: raw_pv.len(),
            });
        }

        let digest = B256::from_slice(raw_pv);
        if digest == B256::ZERO {
            return Err(ProofVerificationError::ZeroJournalField { field: "journalDigest" });
        }
        if digest != expected_digest {
            return Err(ProofVerificationError::JournalDigestMismatch {
                expected: expected_digest,
                actual: digest,
            });
        }

        Ok(digest)
    }

    /// Validates a PLONK (SNARK) proof structurally and runs local SP1 PLONK verification against
    /// `aggregation_vk`.
    pub fn verify_plonk(
        proof: &SP1ProofWithPublicValues,
        aggregation_vk: &SP1VerifyingKey,
        request: &SnarkPlonkProofRequest,
        expected_digest: B256,
    ) -> Result<B256, ProofVerificationError> {
        let digest = Self::verify_plonk_structure(proof, request, expected_digest)?;

        Self::light_verifier()
            .verify(proof, aggregation_vk, None)
            .map_err(|e| ProofVerificationError::Sp1Verification(e.to_string()))?;

        Ok(digest)
    }

    /// Verifies a downloaded compressed (STARK) proof and encodes it into a [`ProofResult`].
    pub async fn verify_and_encode_compressed(
        proof: SP1ProofWithPublicValues,
        range_vk: Arc<SP1VerifyingKey>,
        request: ZkProofRequest,
        expected_rollup_config_hash: B256,
        backend_session_id: &str,
    ) -> Result<ProofResult, ZkProverError> {
        let (verified_proof, _) = Self::verify_compressed_async(
            proof,
            range_vk,
            request,
            expected_rollup_config_hash,
            backend_session_id,
        )
        .await?;
        Ok(ProofResult::Compressed(Self::encode_proof(&verified_proof)?))
    }

    /// Verifies the aggregated range proof and downloaded PLONK (SNARK) proof against `request`,
    /// derives the expected aggregation journal digest internally, and encodes the PLONK proof into
    /// a [`ProofResult`].
    pub async fn verify_and_encode_plonk(
        plonk_proof: SP1ProofWithPublicValues,
        range_proof: SP1ProofWithPublicValues,
        request: SnarkPlonkProofRequest,
        keys: SuccinctVerificationKeys,
        snark_backend_session_id: &str,
        range_backend_session_id: &str,
    ) -> Result<ProofResult, ZkProverError> {
        let (_, boot_info) = Self::verify_compressed_async(
            range_proof,
            Arc::clone(&keys.range_vk),
            request.proof.clone(),
            keys.committed_rollup_config_hash,
            range_backend_session_id,
        )
        .await?;
        let expected_digest =
            Self::expected_aggregation_digest(&boot_info, &keys.range_vk, request.prover_address);
        let session_id = snark_backend_session_id.to_owned();
        let aggregation_vk = keys.aggregation_vk;
        let verified_proof = tokio::task::spawn_blocking(move || {
            Self::verify_plonk(&plonk_proof, &aggregation_vk, &request, expected_digest)?;
            Ok::<_, ProofVerificationError>(plonk_proof)
        })
        .await
        .map_err(|e| ZkProverError::Verification {
            backend_session_id: session_id.clone(),
            source: Box::new(ProofVerificationError::Sp1Verification(format!(
                "PLONK verification task failed to join: {e}"
            ))),
        })?
        .map_err(|e| ZkProverError::Verification {
            backend_session_id: session_id,
            source: Box::new(e),
        })?;
        Ok(ProofResult::SnarkPlonk(SnarkPlonkProofResult {
            proof: Self::encode_proof(&verified_proof)?,
        }))
    }

    /// Serializes a verified SP1 receipt into a [`ZkProofResult`].
    pub fn encode_proof(proof: &SP1ProofWithPublicValues) -> Result<ZkProofResult, ZkProverError> {
        let encoded =
            bincode::serde::encode_to_vec(proof, bincode::config::standard()).map_err(|e| {
                ZkProverError::Backend(
                    std::io::Error::other(format!("failed to serialize proof: {e}")).into(),
                )
            })?;
        Ok(ZkProofResult { zk_vm: ZkVm::Sp1, proof: encoded.into(), execution_stats: None })
    }
}

#[cfg(test)]
mod tests {
    use std::{num::NonZeroU64, sync::Arc};

    use alloy_primitives::{Address, B256, Bytes, U256, hex, keccak256};
    use base_proof_zk_host::ZkProverError;
    use base_proof_zk_utils::boot::BootInfoStruct;
    use base_prover_service_protocol::{SnarkPlonkProofRequest, ZkBackend, ZkProofRequest, ZkVm};
    use sp1_sdk::{
        HashableKey, SP1_CIRCUIT_VERSION, SP1Proof, SP1ProofMode, SP1ProofWithPublicValues,
        SP1PublicValues, SP1VerifyingKey,
    };

    use super::{ProofVerificationError, SuccinctProofVerifier, SuccinctVerificationKeys};

    const EXPECTED_ROLLUP_CONFIG_HASH: B256 = B256::repeat_byte(0x44);

    fn sample_request() -> ZkProofRequest {
        ZkProofRequest {
            start_block_number: 100,
            number_of_blocks_to_prove: 20,
            sequence_window: None,
            l1_head: Some(B256::repeat_byte(0x11)),
            schedule_l2_block_number: None,
            intermediate_block_interval: NonZeroU64::new(10).unwrap(),
            zk_vm: ZkVm::Sp1,
            zk_backend: ZkBackend::Cluster,
        }
    }

    fn sample_snark_request() -> SnarkPlonkProofRequest {
        SnarkPlonkProofRequest {
            proof: sample_request(),
            prover_address: Address::repeat_byte(0xaa),
        }
    }

    fn sample_boot_info() -> BootInfoStruct {
        let mid_root = B256::repeat_byte(0x31);
        let post_root = B256::repeat_byte(0x33);
        let mut intermediate_roots = Vec::with_capacity(64);
        intermediate_roots.extend_from_slice(mid_root.as_slice());
        intermediate_roots.extend_from_slice(post_root.as_slice());

        BootInfoStruct {
            l1Head: B256::repeat_byte(0x11),
            l2PreRoot: B256::repeat_byte(0x22),
            l2PostRoot: post_root,
            l2PreBlockNumber: 100,
            l2BlockNumber: 120,
            rollupConfigHash: EXPECTED_ROLLUP_CONFIG_HASH,
            scheduleId: B256::repeat_byte(0x55),
            intermediateBlockInterval: 10,
            intermediateRoots: Bytes::from(intermediate_roots),
        }
    }

    fn dummy_vk() -> SP1VerifyingKey {
        let (vk, _): (SP1VerifyingKey, _) =
            bincode::serde::decode_from_slice(&[0u8; 512], bincode::config::standard())
                .expect("zeroed verifying key should decode");
        vk
    }

    fn compressed_proof_with_public_values(
        public_values: SP1PublicValues,
    ) -> SP1ProofWithPublicValues {
        SP1ProofWithPublicValues::create_mock_proof(
            &dummy_vk(),
            public_values,
            SP1ProofMode::Compressed,
            SP1_CIRCUIT_VERSION,
        )
    }

    fn compressed_proof_with_boot_info(boot_info: &BootInfoStruct) -> SP1ProofWithPublicValues {
        let mut public_values = SP1PublicValues::new();
        public_values.write(boot_info);
        compressed_proof_with_public_values(public_values)
    }

    fn plonk_proof(encoded_proof: &str, public_values: &[u8]) -> SP1ProofWithPublicValues {
        let mut proof = SP1ProofWithPublicValues {
            proof: SP1Proof::Plonk(Default::default()),
            public_values: SP1PublicValues::from(public_values),
            sp1_version: SP1_CIRCUIT_VERSION.to_owned(),
            tee_proof: None,
        };
        if let SP1Proof::Plonk(plonk) = &mut proof.proof {
            plonk.encoded_proof = encoded_proof.to_owned();
            plonk.plonk_vkey_hash = SuccinctProofVerifier::expected_plonk_vkey_hash().0;
        }
        proof
    }

    /// Builds a PLONK receipt whose version, selector hash, `public_inputs`, and 96-byte metadata
    /// header all satisfy SP1's pre-pairing checks so local verification reaches gnark PLONK
    /// proof decoding/verification.
    fn forged_plonk_with_consistent_inputs(
        aggregation_vk: &SP1VerifyingKey,
        digest: B256,
    ) -> SP1ProofWithPublicValues {
        let public_values = SP1PublicValues::from(digest.as_slice());
        let vkey_hash_dec = U256::from_be_bytes(aggregation_vk.bytes32_raw()).to_string();
        let pv_hash_dec = public_values.hash_bn254().to_string();
        let vk_root_bytes = *sp1_verifier::VK_ROOT_BYTES;
        let vk_root_dec = U256::from_be_bytes(vk_root_bytes).to_string();

        // Metadata prefix inside `encoded_proof`: exit_code(32) || vk_root(32) || proof_nonce(32).
        let mut encoded_bytes = Vec::with_capacity(96 + 128);
        encoded_bytes.extend_from_slice(&[0u8; 32]);
        encoded_bytes.extend_from_slice(&vk_root_bytes);
        encoded_bytes.extend_from_slice(&[0u8; 32]);
        encoded_bytes.extend_from_slice(&[0xab; 128]);

        let mut proof = plonk_proof(&hex::encode(encoded_bytes), digest.as_slice());
        if let SP1Proof::Plonk(plonk) = &mut proof.proof {
            plonk.public_inputs =
                [vkey_hash_dec, pv_hash_dec, "0".to_owned(), vk_root_dec, "0".to_owned()];
        }
        proof
    }

    #[test]
    fn verify_compressed_journal_accepts_matching_boot_info() {
        let request = sample_request();
        let boot_info = sample_boot_info();
        let proof = compressed_proof_with_boot_info(&boot_info);

        let decoded = SuccinctProofVerifier::verify_compressed_journal(
            &proof,
            &request,
            EXPECTED_ROLLUP_CONFIG_HASH,
        )
        .expect("matching compressed journal must pass");
        assert_eq!(decoded.l2PreBlockNumber, 100);
        assert_eq!(decoded.l2BlockNumber, 120);
        assert_eq!(decoded.l1Head, B256::repeat_byte(0x11));
        assert_eq!(decoded.rollupConfigHash, EXPECTED_ROLLUP_CONFIG_HASH);
    }

    #[test]
    fn verify_compressed_rejects_mock_proof_via_sp1_verifier() {
        let request = sample_request();
        let vk = dummy_vk();
        let mock = compressed_proof_with_boot_info(&sample_boot_info());

        // `create_mock_proof(Compressed)` leaves the recursion proof's public values empty, so SP1's
        // verifier rejects it as invalid public values after checking `sp1_version`.
        let err = SuccinctProofVerifier::verify_compressed(
            &mock,
            &vk,
            &request,
            EXPECTED_ROLLUP_CONFIG_HASH,
        )
        .expect_err("mock compressed proof must fail SP1 verification");
        assert!(
            matches!(err, ProofVerificationError::Sp1Verification(ref msg) if msg.contains("Invalid public values") && !msg.contains("Version mismatch")),
            "expected SP1 invalid public values error, got: {err:?}"
        );
    }

    #[test]
    fn verify_compressed_journal_rejects_wrong_stage_and_tee() {
        let request = sample_request();

        let plonk = plonk_proof("abcd", &[0x11; 32]);
        let err = SuccinctProofVerifier::verify_compressed_journal(
            &plonk,
            &request,
            EXPECTED_ROLLUP_CONFIG_HASH,
        )
        .expect_err("PLONK proof must be rejected for compressed request");
        assert!(matches!(
            err,
            ProofVerificationError::WrongProofStage { expected: "Compressed", actual: "Plonk" }
        ));

        let mut tee = compressed_proof_with_boot_info(&sample_boot_info());
        tee.tee_proof = Some(vec![0xee; 8]);
        let err = SuccinctProofVerifier::verify_compressed_journal(
            &tee,
            &request,
            EXPECTED_ROLLUP_CONFIG_HASH,
        )
        .expect_err("TEE-2FA receipt must be rejected");
        assert!(matches!(err, ProofVerificationError::TeeProofNotSupported));
    }

    #[test]
    fn verify_compressed_journal_rejects_empty_corrupt_and_trailing_public_values() {
        let request = sample_request();
        let empty = compressed_proof_with_public_values(SP1PublicValues::new());
        let corrupt = compressed_proof_with_public_values(SP1PublicValues::from(&[0xff; 8][..]));

        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &empty,
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::DecodePublicValues(_))
        ));
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &corrupt,
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::DecodePublicValues(_))
        ));

        let mut pv = SP1PublicValues::new();
        pv.write(&sample_boot_info());
        pv.write_slice(&[0xaa, 0xbb]);
        let trailing = compressed_proof_with_public_values(pv);
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &trailing,
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::TrailingPublicValuesBytes { .. })
        ));
    }

    #[test]
    fn verify_compressed_journal_rejects_oversized_intermediate_roots_length_prefix() {
        let request = sample_request();
        let mut crafted =
            bincode::serde::encode_to_vec(sample_boot_info(), bincode::config::legacy())
                .expect("sample boot info should encode");
        // Overwrite the final `Bytes` (`intermediateRoots`) u64 length prefix with 2^62. Without a
        // bincode decode limit, bincode allocates `vec![0u8; 2^62]` and aborts the process.
        let roots_len_offset = crafted.len() - 64 - 8;
        crafted[roots_len_offset..roots_len_offset + 8]
            .copy_from_slice(&(1u64 << 62).to_le_bytes());
        crafted.truncate(roots_len_offset + 8);

        let proof = compressed_proof_with_public_values(SP1PublicValues::from(crafted.as_slice()));
        let err = SuccinctProofVerifier::verify_compressed_journal(
            &proof,
            &request,
            EXPECTED_ROLLUP_CONFIG_HASH,
        )
        .expect_err("oversized intermediateRoots length prefix must fail decode without aborting");
        assert!(matches!(err, ProofVerificationError::DecodePublicValues(_)));
    }

    #[test]
    fn verify_compressed_journal_rejects_mismatched_fields() {
        let request = sample_request();

        let mut bad_start = sample_boot_info();
        bad_start.l2PreBlockNumber = 99;
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&bad_start),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::StartBlockMismatch { expected: 100, actual: 99 })
        ));

        let mut bad_end = sample_boot_info();
        bad_end.l2BlockNumber = 121;
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&bad_end),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::EndBlockMismatch { expected: 120, actual: 121 })
        ));

        let mut bad_interval = sample_boot_info();
        bad_interval.intermediateBlockInterval = 5;
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&bad_interval),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::IntermediateBlockIntervalMismatch {
                expected: 10,
                actual: 5,
            })
        ));

        let mut bad_l1_head = sample_boot_info();
        bad_l1_head.l1Head = B256::repeat_byte(0x99);
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&bad_l1_head),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::L1HeadMismatch { .. })
        ));

        let mut bad_rollup = sample_boot_info();
        bad_rollup.rollupConfigHash = B256::repeat_byte(0x77);
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&bad_rollup),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::RollupConfigHashMismatch { .. })
        ));
    }

    #[test]
    fn verify_compressed_journal_rejects_zero_fields_and_bad_intermediate_roots() {
        let pinned_zero_l1_request =
            ZkProofRequest { l1_head: Some(B256::ZERO), ..sample_request() };
        let mut zero_l1 = sample_boot_info();
        zero_l1.l1Head = B256::ZERO;
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&zero_l1),
                &pinned_zero_l1_request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::ZeroJournalField { field: "l1Head" })
        ));

        let request = sample_request();
        let mut zero_pre = sample_boot_info();
        zero_pre.l2PreRoot = B256::ZERO;
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&zero_pre),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::ZeroJournalField { field: "l2PreRoot" })
        ));

        let mut zero_config = sample_boot_info();
        zero_config.rollupConfigHash = B256::ZERO;
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&zero_config),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::ZeroJournalField { field: "rollupConfigHash" })
        ));

        let mut bad_roots_len = sample_boot_info();
        bad_roots_len.intermediateRoots = Bytes::from(vec![0x33; 32]);
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&bad_roots_len),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::IntermediateRootsLengthMismatch {
                expected: 64,
                actual: 32,
            })
        ));

        let mut bad_final_root = sample_boot_info();
        bad_final_root.intermediateRoots = Bytes::from(vec![0x99; 64]);
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&bad_final_root),
                &request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::FinalIntermediateRootMismatch { .. })
        ));
    }

    #[test]
    fn expected_aggregation_digest_matches_guest_packed_layout() {
        let boot_info = sample_boot_info();
        let mut vk_bytes = [0u8; 512];
        vk_bytes[0] = 7;
        vk_bytes[4] = 11;
        let (vk, _): (SP1VerifyingKey, _) =
            bincode::serde::decode_from_slice(&vk_bytes, bincode::config::standard())
                .expect("non-zero verifying key should decode");
        assert_ne!(
            vk.hash_bytes(),
            vk.bytes32_raw(),
            "test VK must distinguish hash_bytes() from bytes32_raw()"
        );
        let prover_address = Address::repeat_byte(0xaa);

        // Independently pack the 10 `AggregationOutputs` fields in the exact Solidity order from
        // `crates/proof/zk/programs/succinct/aggregation/src/main.rs`.
        let mut expected_packed = Vec::new();
        expected_packed.extend_from_slice(prover_address.as_slice());
        expected_packed.extend_from_slice(boot_info.l1Head.as_slice());
        expected_packed.extend_from_slice(boot_info.l2PreRoot.as_slice());
        expected_packed.extend_from_slice(&boot_info.l2PreBlockNumber.to_be_bytes());
        expected_packed.extend_from_slice(boot_info.l2PostRoot.as_slice());
        expected_packed.extend_from_slice(&boot_info.l2BlockNumber.to_be_bytes());
        expected_packed.extend_from_slice(boot_info.intermediateRoots.as_ref());
        expected_packed.extend_from_slice(boot_info.rollupConfigHash.as_slice());
        for word in vk.hash_u32() {
            expected_packed.extend_from_slice(&word.to_be_bytes());
        }
        expected_packed.extend_from_slice(boot_info.scheduleId.as_slice());
        let expected_digest = keccak256(&expected_packed);

        let got =
            SuccinctProofVerifier::expected_aggregation_digest(&boot_info, &vk, prover_address);
        assert_eq!(got, expected_digest);
        assert_ne!(
            got,
            SuccinctProofVerifier::expected_aggregation_digest(
                &boot_info,
                &vk,
                Address::repeat_byte(0xbb),
            )
        );
    }

    #[test]
    fn verify_plonk_structure_rejects_bad_stage_mock_hex_vkey_hash_and_digest() {
        let request = sample_snark_request();
        let expected_digest = B256::repeat_byte(0x11);

        let wrong_stage = compressed_proof_with_boot_info(&sample_boot_info());
        assert!(matches!(
            SuccinctProofVerifier::verify_plonk_structure(&wrong_stage, &request, expected_digest),
            Err(ProofVerificationError::WrongProofStage {
                expected: "Plonk",
                actual: "Compressed",
            })
        ));

        let mock = plonk_proof("", expected_digest.as_slice());
        assert!(matches!(
            SuccinctProofVerifier::verify_plonk_structure(&mock, &request, expected_digest),
            Err(ProofVerificationError::EmptyProof)
        ));

        let bad_hex = plonk_proof("zzzz", expected_digest.as_slice());
        assert!(matches!(
            SuccinctProofVerifier::verify_plonk_structure(&bad_hex, &request, expected_digest),
            Err(ProofVerificationError::InvalidProofHex(_))
        ));

        let mut bad_vkey_hash = plonk_proof("abcd", expected_digest.as_slice());
        if let SP1Proof::Plonk(plonk) = &mut bad_vkey_hash.proof {
            plonk.plonk_vkey_hash = [0u8; 32];
        }
        assert!(matches!(
            SuccinctProofVerifier::verify_plonk_structure(
                &bad_vkey_hash,
                &request,
                expected_digest,
            ),
            Err(ProofVerificationError::PlonkVkeyHashMismatch { .. })
        ));

        let mut tee = plonk_proof("abcd", expected_digest.as_slice());
        tee.tee_proof = Some(vec![0x01; 4]);
        assert!(matches!(
            SuccinctProofVerifier::verify_plonk_structure(&tee, &request, expected_digest),
            Err(ProofVerificationError::TeeProofNotSupported)
        ));

        let empty_journal = plonk_proof("abcd", &[]);
        assert!(matches!(
            SuccinctProofVerifier::verify_plonk_structure(
                &empty_journal,
                &request,
                expected_digest,
            ),
            Err(ProofVerificationError::InvalidJournalLength { expected: 32, actual: 0 })
        ));

        let zero_journal = plonk_proof("abcd", &[0u8; 32]);
        assert!(matches!(
            SuccinctProofVerifier::verify_plonk_structure(&zero_journal, &request, expected_digest),
            Err(ProofVerificationError::ZeroJournalField { field: "journalDigest" })
        ));

        let wrong_digest = plonk_proof("abcd", &[0x22; 32]);
        assert!(matches!(
            SuccinctProofVerifier::verify_plonk_structure(&wrong_digest, &request, expected_digest),
            Err(ProofVerificationError::JournalDigestMismatch {
                expected,
                actual,
            }) if expected == expected_digest && actual == B256::repeat_byte(0x22)
        ));
    }

    #[test]
    fn verify_plonk_reaches_gnark_plonk_verifier_and_rejects_forged_proof() {
        let vk = dummy_vk();
        let request = sample_snark_request();
        let expected_digest = SuccinctProofVerifier::expected_aggregation_digest(
            &sample_boot_info(),
            &vk,
            request.prover_address,
        );
        let forged = forged_plonk_with_consistent_inputs(&vk, expected_digest);

        let err = SuccinctProofVerifier::verify_plonk(&forged, &vk, &request, expected_digest)
            .expect_err("forged PLONK proof must fail local gnark PLONK verification");
        let ProofVerificationError::Sp1Verification(msg) = err else {
            panic!("expected ProofVerificationError::Sp1Verification, got: {err:?}");
        };
        assert!(
            !msg.contains("VersionMismatch")
                && !msg.contains("Version mismatch")
                && !msg.contains("vk_root mismatch")
                && !msg.contains("verifying key does not match")
                && !msg.contains("metadata does not match"),
            "test must reach gnark PLONK verification rather than failing an earlier pre-check: {msg}"
        );
    }

    #[tokio::test]
    async fn verify_and_encode_plonk_rejects_unverified_range_proof_with_range_session_id() {
        let vk = Arc::new(dummy_vk());
        let request = sample_snark_request();
        let range_proof = compressed_proof_with_boot_info(&sample_boot_info());
        let expected_digest = SuccinctProofVerifier::expected_aggregation_digest(
            &sample_boot_info(),
            &vk,
            request.prover_address,
        );
        let forged_plonk = forged_plonk_with_consistent_inputs(&vk, expected_digest);
        let keys = SuccinctVerificationKeys {
            range_vk: Arc::clone(&vk),
            aggregation_vk: vk,
            committed_rollup_config_hash: EXPECTED_ROLLUP_CONFIG_HASH,
        };

        let err = SuccinctProofVerifier::verify_and_encode_plonk(
            forged_plonk,
            range_proof,
            request,
            keys,
            "snark-session-1",
            "range-session-1",
        )
        .await
        .expect_err("mock range proof must fail verification before PLONK verification");
        assert!(matches!(
            err,
            ZkProverError::Verification { ref backend_session_id, .. }
                if backend_session_id == "range-session-1"
        ));
    }

    #[test]
    fn verify_compressed_journal_rejects_unpinned_zero_l1_head_and_root_length_overflow() {
        let unpinned = ZkProofRequest { l1_head: None, ..sample_request() };
        let valid = compressed_proof_with_boot_info(&sample_boot_info());
        SuccinctProofVerifier::verify_compressed_journal(
            &valid,
            &unpinned,
            EXPECTED_ROLLUP_CONFIG_HASH,
        )
        .expect("unpinned request with non-zero l1Head should pass");

        let mut zero_l1 = sample_boot_info();
        zero_l1.l1Head = B256::ZERO;
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&zero_l1),
                &unpinned,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::ZeroJournalField { field: "l1Head" })
        ));

        let huge_request = ZkProofRequest {
            start_block_number: 0,
            number_of_blocks_to_prove: u64::MAX,
            intermediate_block_interval: NonZeroU64::MIN,
            ..sample_request()
        };
        let mut huge_boot = sample_boot_info();
        huge_boot.l2PreBlockNumber = 0;
        huge_boot.l2BlockNumber = u64::MAX;
        huge_boot.intermediateBlockInterval = 1;
        assert!(matches!(
            SuccinctProofVerifier::verify_compressed_journal(
                &compressed_proof_with_boot_info(&huge_boot),
                &huge_request,
                EXPECTED_ROLLUP_CONFIG_HASH,
            ),
            Err(ProofVerificationError::IntermediateRootsLengthOverflow { root_count: u64::MAX })
        ));
    }

    #[test]
    fn verify_plonk_rejects_version_mismatch_and_wrong_vkey() {
        let vk = dummy_vk();
        let request = sample_snark_request();
        let expected_digest = SuccinctProofVerifier::expected_aggregation_digest(
            &sample_boot_info(),
            &vk,
            request.prover_address,
        );

        let mut wrong_version = forged_plonk_with_consistent_inputs(&vk, expected_digest);
        wrong_version.sp1_version = "v0.0.0-wrong".to_owned();
        let err =
            SuccinctProofVerifier::verify_plonk(&wrong_version, &vk, &request, expected_digest)
                .expect_err("wrong SP1 version must fail");
        assert!(
            matches!(err, ProofVerificationError::Sp1Verification(ref msg) if msg.contains("v0.0.0-wrong")),
            "expected version mismatch error, got: {err:?}"
        );

        let mut wrong_vkey = forged_plonk_with_consistent_inputs(&vk, expected_digest);
        if let SP1Proof::Plonk(plonk) = &mut wrong_vkey.proof {
            plonk.public_inputs[0] = "1".to_owned();
        }
        let err = SuccinctProofVerifier::verify_plonk(&wrong_vkey, &vk, &request, expected_digest)
            .expect_err("mismatched aggregation vkey hash must fail");
        assert!(
            matches!(err, ProofVerificationError::Sp1Verification(ref msg) if msg.contains("verifying key does not match")),
            "expected invalid verification key error, got: {err:?}"
        );
    }
}
