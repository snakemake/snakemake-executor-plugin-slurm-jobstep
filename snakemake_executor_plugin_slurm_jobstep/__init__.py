__author__ = "David Lähnemann, Johannes Köster, Christian Meesters"
__copyright__ = "Copyright 2023, David Lähnemann, Johannes Köster, Christian Meesters"
__email__ = "johannes.koester@uni-due.de"
__license__ = "MIT"

import base64
import binascii
import os
import socket
import subprocess
import sys
import json
import ast
import re
import zlib
from dataclasses import dataclass, field

from typing import cast, Optional

from snakemake.settings.types import StorageSettings

from snakemake_interface_executor_plugins.executors.base import SubmittedJobInfo
from snakemake_interface_executor_plugins.executors.real import RealExecutor
from snakemake_interface_executor_plugins.jobs import (
    JobExecutorInterface,
)
from snakemake_interface_executor_plugins.settings import (
    CommonSettings,
    ExecMode,
    ExecutorSettingsBase,
)
from snakemake_interface_common.exceptions import WorkflowError

from .stagein import (
    ensure_stage_in_directory,
    get_file_system_size,
    is_ondemand_eligible,
    get_file_size,
    check_filesystem_availability,
    stage_in_sbcast,
    stage_in_scp,
)

# Required:
# Specify common settings shared by various executors.
common_settings = CommonSettings(
    # define whether your executor plugin executes locally
    # or remotely. In virtually all cases, it will be remote execution
    # (cluster, cloud, etc.). Only Snakemake's standard execution
    # plugins (snakemake-executor-plugin-dryrun, snakemake-executor-plugin-local)
    # are expected to specify False here.
    non_local_exec=True,
    # Define whether your executor plugin implies that there is no shared
    # filesystem (True) or not (False).
    # This is e.g. the case for cloud execution.
    implies_no_shared_fs=False,
    job_deploy_sources=False,
    pass_default_storage_provider_args=True,
    pass_default_resources_args=True,
    pass_envvar_declarations_to_cmd=False,
    auto_deploy_default_storage_provider=False,
    spawned_jobs_assume_shared_fs=True,
)


@dataclass
class ExecutorSettings(ExecutorSettingsBase):
    """Settings for the SLURM jobstep executor plugin."""

    pass_command_as_script: bool = field(
        default=False,
        metadata={
            "help": (
                "Pass to srun the command to be executed as a shell script "
                "(fed through stdin) instead of wrapping it in the command line "
                "call. Useful when a limit exists on SLURM command line length (ie. "
                "max_submit_line_size). (internal use only)"
            ),
            "env_var": False,
            "required": False,
        },
    )
    node_local_prefix: Optional[str] = field(
        default=None,
        metadata={
            "help": ("Used to pass a path to a node local directory"),
            "env_var": False,
            "required": False,
        },
    )
    array_execs: str = field(
        default="",
        metadata={
            "help": (
                "When a job array is used, this flag, will receive all job excec "
                "strings as a json dict. (internal use only)"
            ),
            "env_var": False,
            "required": False,
        },
    )


# Required:
# Implementation of your executor
class Executor(RealExecutor):
    def __post_init__(self):
        # These environment variables are set by SLURM.
        # only needed for commented out jobstep handling below
        self.jobid = os.getenv("SLURM_JOB_ID")
        # we consider this job to be a GPU job, if a GPU has been reserved
        self.gpu_job = os.getenv("SLURM_GPUS")
        # check if SLURM_ARRAY_TASK_ID is set, to determine whether this
        # is a job array task
        self.job_array_task = os.getenv("SLURM_ARRAY_TASK_ID") is not None

        # Read inherited attempt from outer executor via ExecutorSettings
        inherited_attempt = getattr(
            self.workflow.executor_settings, "_inherited_attempt", 0
        )
        if inherited_attempt > 0:
            self.inherited_attempt = inherited_attempt
            self.logger.info(
                f"Inherited attempt state from outer executor: {self.inherited_attempt}"
            )
        else:
            self.inherited_attempt = None

        # CRITICAL FIX: Disable retries for all rules in inner executor
        # The outer executor (sbatch) handles all retries
        for rule in self.workflow.rules:
            if rule.restart_times > 0:
                self.logger.debug(
                    f"Forcing restart_times=0 for rule {rule.name} in inner executor "
                    f"(was {rule.restart_times})"
                )
                rule._restart_times = 0

        # print environment variables for debugging purposes
        # self.logger.debug(f"environment: {os.environ}")
        self.logger.debug(f"Storage settings: {self.workflow.storage_settings}")
        self.node_local_prefix = None
        # check whether the remote path is present - then decode as it is base64 encoded
        if self.workflow.executor_settings.node_local_prefix:
            decoded_prefix = base64.b64decode(
                self.workflow.executor_settings.node_local_prefix
            ).decode("utf-8")
            expanded_prefix = os.path.expandvars(decoded_prefix)
            # expanded_prefix = expand_node_local_prefix(
            #    self.workflow.executor_settings.node_local_prefix
            # )
            self.logger.debug(f"Using node local prefix: {expanded_prefix}")
            self.node_local_prefix = expanded_prefix
            # we check the existence of this directory on all nodes only once:
            ensure_stage_in_directory(expanded_prefix)

    @property
    def remote_storage_prefix(self) -> str | None:
        """
        Here, we consider the remote storage prefix to be a property of the
        executor, because it is inherent to the execution environment on a
        cluster.
        """
        storage_settings = cast(StorageSettings, self.workflow.storage_settings)
        return storage_settings.remote_job_local_storage_prefix

    def run_job(self, job: JobExecutorInterface):
        # Temporarily override attempt for resource calculation if inherited
        if self.inherited_attempt is not None:
            original_attempt = job.attempt
            self.logger.debug(
                f"Using inherited attempt {self.inherited_attempt} for resource calculation "
                f"(job reports attempt {original_attempt})"
            )
            job.attempt = self.inherited_attempt
            job.reset_params_and_resources()
        else:
            original_attempt = None

        try:
            self._run_job_impl(job)
        finally:
            # CRITICAL: Restore original attempt so Snakemake can track completion
            if original_attempt is not None:
                job.attempt = original_attempt
                job.reset_params_and_resources()
                self.logger.debug(f"Restored job attempt to {original_attempt}")

    def _run_job_impl(self, job: JobExecutorInterface):
        # Implement here how to run a job.
        # You can access the job's resources, etc.
        # via the job object.
        # After submitting the job, you have to call
        # self.report_job_submission(job_info).
        # with job_info being of type
        # snakemake_interface_executor_plugins.executors.base.SubmittedJobInfo.

        for n, inputfile in enumerate(job.input):
            self.logger.debug(
                f"Checking input file {inputfile} with flags {inputfile.flags}"
            )
            self.logger.debug(
                f"is_ondemand_eligible: {is_ondemand_eligible(inputfile)}"
            )
            if self.node_local_prefix and is_ondemand_eligible(inputfile):
                # if the file size is < 2GB, we use sbcast, otherwise scp
                size = get_file_size(inputfile)
                if size is not None and size > check_filesystem_availability(
                    self.node_local_prefix
                ):
                    available = check_filesystem_availability(self.node_local_prefix)
                    raise WorkflowError(
                        "Not enough available space on filesystem for "
                        f"staging in {inputfile} (size: {size} GB, "
                        f"available: {available} GB)."
                    )
                if size is not None and size <= 4:
                    self.logger.debug(
                        f"Staging in {inputfile} via sbcast (size: {size} GB)"
                    )
                    staged_path = stage_in_sbcast(inputfile, self.node_local_prefix)
                else:
                    self.logger.debug(
                        f"Staging in {inputfile} via scp (size: {size} bytes)"
                    )
                    staged_path = stage_in_scp(inputfile, self.node_local_prefix)
                if size is not None:
                    remaining_stage_in_space = get_file_system_size(
                        self.node_local_prefix
                    )
                    remaining_stage_in_space -= size
                # next we need to correct the job's input path to point to the
                # staged file
                job.input[n] = staged_path
            elif is_ondemand_eligible(inputfile):
                self.logger.debug(
                    "Skipping stage-in for on-demand eligible input because no "
                    "node_local_prefix is configured."
                )

        jobsteps = dict()
        call = None
        srun_script = None
        # TODO revisit special handling for group job levels via srun at a later stage
        # if job.is_group():

        #     def get_call(level_job, aux=""):
        #         # we need this calculation, because of srun's greediness and
        #         # SLURM's limits: it is not able to limit the memory if we divide the
        #         # job per CPU by itself.

        #         level_mem = level_job.resources.get("mem_mb")
        #         if isinstance(level_mem, TBDString):
        #             level_mem = 100

        #         mem_per_cpu = max(level_mem // level_job.threads, 100)
        #         exec_job = self.format_job_exec(level_job)

        #         # Note: The '--exlusive' flag is a prevention for triggered job steps
        #         #       within an allocation to oversubscribe within a given c-group.
        #         #       As we are dealing only with smp software
        #         #       the '--ntasks' is explicitly set to 1 by '-n1' per group job
        #         #       (step).
        #         return (
        #             f"srun -J {job.groupid} --jobid {self.jobid}"
        #             f" --mem-per-cpu {mem_per_cpu} -c {level_job.threads}"
        #             f" --exclusive -n 1 {aux} {exec_job}"
        #         )

        #     for level in list(job.toposorted):
        #         # we need to ensure order - any:
        #         level_list = list(level)
        #         for level_job in level_list[:-1]:
        #             jobsteps[level_job] = subprocess.Popen(
        #                 get_call(level_job), shell=True
        #             )
        #         # now: the last one
        #         # this way, we ensure that level jobs depending on the current level
        #         # get started
        if "mpi" in job.resources.keys():
            # MPI job:
            # No need to prepend `srun`, as this will happen inside of the job's shell
            # command or script (!).
            # The following call invokes snakemake, which in turn takes care of all
            # auxiliary work around the actual command
            # like remote file support, benchmark setup, error handling, etc.
            # AND there can be stuff around the srun call within the job, like any
            # commands which should be executed before.
            call = self.format_job_exec(job)
        # this is an array job
        elif self.job_array_task and self.workflow.executor_settings.array_execs:
            array_index = int(os.getenv("SLURM_ARRAY_TASK_ID"))
            if _is_first_array_task(array_index):
                raw_call = self.format_job_exec(job)
                call = strip_array_execs_option(raw_call)
                self.logger.debug(
                    f"Using raw call for first array task index {array_index}: {call}"
                )
            else:
                call = _decompress_array_task_call(
                    self.workflow.executor_settings.array_execs,
                    array_index,
                )
                self.logger.debug(
                    f"Decompressed call for array index {array_index}: {call}"
                )
        else:
            # SMP job, execute snakemake with srun, to ensure proper placing of threaded
            # executables within the c-group
            # The -n1 is important to avoid that srun executes the given command
            # multiple times, depending on the relation between
            # cpus per task and the number of CPU cores.

            # as of v22.11.0, the --cpu-per-task flag is needed to ensure that
            # the job can utilize the c-group's resources.
            # We set the limitation accordingly, assuming the submit executor
            # has set the resources correctly.

            call = "srun -n1 --cpu-bind=q "
            call += f" {get_cpu_setting(job, self.gpu_job)} "
            call += f" {get_gpu_setting(job)} "
            call += f" {get_node_setting(job)} "
            if self.workflow.executor_settings.pass_command_as_script:
                # format the job to execute with all the snakemake parameters
                # into a script
                srun_script = self.format_job_exec(job)
                # the process will read the srun script from stdin
                call += " sh -s"
            else:
                call += f" {self.format_job_exec(job)}"

        self.logger.debug(f"This job is a group job: {job.is_group()}")
        self.logger.debug(f"The call for this job is: {call}")
        self.logger.debug(f"Job is running on host: {socket.gethostname()}")
        if srun_script is not None:
            self.logger.debug(f"The script for this job is: \n{srun_script}")
        # this dict is to support the to be implemented feature of oversubscription in
        # "ordinary" group jobs.
        # Sanitize inherited SLURM task/GPU settings for nested srun:
        # these are allocation-level values and can conflict with explicit step flags.
        popen_env = os.environ.copy()
        # Nested srun should not inherit parent step resource defaults.
        # Keep only allocation identity-related SLURM vars.
        keep_slurm = {
            "SLURM_JOB_ID",
            "SLURM_JOBID",
            "SLURM_ARRAY_JOB_ID",
            "SLURM_ARRAY_TASK_ID",
            "SLURM_ARRAY_TASK_MIN",
            "SLURM_ARRAY_TASK_MAX",
            "SLURM_ARRAY_TASK_STEP",
            "SLURM_CLUSTER_NAME",
            "SLURM_SUBMIT_DIR",
            "SLURM_SUBMIT_HOST",
            "SLURM_MEM_PER_CPU",
            "SLURM_MEM_PER_NODE",
            "SLURM_CONF",
        }
        for var in list(popen_env):
            if var.startswith("SLURM_") and var not in keep_slurm:
                popen_env.pop(var, None)
            # Also drop inherited client-side defaults for nested srun/sbatch.
            # These can silently add options like GRES/TRES to the inner srun.
            if var.startswith("SRUN_") or var.startswith("SBATCH_"):
                popen_env.pop(var, None)

        jobsteps[job] = subprocess.Popen(
            call,
            shell=True,
            text=True,
            stdin=subprocess.PIPE,
            env=popen_env,
        )
        if srun_script is not None:
            try:
                # pass the srun bash script via stdin
                jobsteps[job].stdin.write(srun_script)
                jobsteps[job].stdin.close()
            except BrokenPipeError:
                # subprocess terminated before reading stdin
                self.logger.error(
                    f"Failed to write script to stdin for job {job}. "
                    "Subprocess may have terminated prematurely."
                )
                self.report_job_error(SubmittedJobInfo(job))
                raise WorkflowError(
                    f"Job {job} failed: subprocess terminated before reading script"
                )

        job_info = SubmittedJobInfo(job)
        self.report_job_submission(job_info)

        # wait until all steps are finished
        if any(proc.wait() != 0 for proc in jobsteps.values()):
            self.report_job_error(job_info)
        else:
            self.report_job_success(job_info)

    def cancel(self):
        pass

    def shutdown(self):
        pass

    def get_python_executable(self):
        return sys.executable

    @property
    def cores(self):
        return "all"

    def get_exec_mode(self) -> ExecMode:
        return ExecMode.REMOTE


def get_cpu_setting(job: JobExecutorInterface, gpu: bool) -> str:
    # per default, we assume that Snakemake's threads are the same as the
    # cpus per task or per gpu. If the user has set the cpus_per_task or
    # cpus_per_gpu explicitly, we use these values.
    cpus_per_task = cpus_per_gpu = job.threads
    # cpus_per_task and cpus_per_gpu are mutually exclusive
    if job.resources.get("cpus_per_task"):
        cpus_per_task = job.resources.cpus_per_task
        if not isinstance(cpus_per_task, int):
            raise WorkflowError(
                f"cpus_per_task must be an integer, but is {cpus_per_task}"
            )
        # If explicetily set to < 0, return an empty string
        # some clusters do not allow CPU settings (e.g. in GPU partitions).
        if cpus_per_task < 0:
            return ""
        # ensure that at least 1 cpu is requested
        # because 0 is not allowed by slurm
        cpus_per_task = max(1, job.resources.cpus_per_task)
        return f"--cpus-per-task={cpus_per_task}"
    elif gpu and job.resources.get("cpus_per_gpu"):
        cpus_per_gpu = job.resources.cpus_per_gpu
        if not isinstance(cpus_per_gpu, int):
            raise WorkflowError(
                f"cpus_per_gpu must be an integer, but is {cpus_per_gpu}"
            )
        # If explicetily set to < 0, return an empty string
        # some clusters do not allow CPU settings (e.g. in GPU partitions).
        # Currently, 0 is not allowed by SLURM.
        if cpus_per_gpu <= 0:
            return ""
        return f"--cpus-per-gpu={cpus_per_gpu}"
    else:
        # Threads can be zero, thus take the max with 1 to make
        # slurm happy.
        return f"--cpus-per-task={max(1, cpus_per_task)}"


def _coerce_int_resource(value, resource_name: str) -> int:
    if not isinstance(value, int):
        raise WorkflowError(f"{resource_name} must be an integer, but is {value}")
    return value


def get_gpu_setting(job: JobExecutorInterface) -> str:
    # Set GPU count explicitly only when requested by workflow resources.
    # Keep this key list short and explicit to avoid accidental mappings.
    gpu_value = None
    for key in ("gpus", "gpu", "nvidia_gpu"):
        value = job.resources.get(key)
        if value is not None:
            gpu_value = _coerce_int_resource(value, key)
            break

    if gpu_value is None or gpu_value <= 0:
        return ""
    return f"--gpus={gpu_value}"


def get_node_setting(job: JobExecutorInterface) -> str:
    # Force single-node step placement unless user provided explicit node count.
    node_value = None
    for key in ("nodes", "node", "slurm_nodes"):
        value = job.resources.get(key)
        if value is not None:
            node_value = _coerce_int_resource(value, key)
            break

    if node_value is None:
        return "--nodes=1"
    if node_value <= 0:
        raise WorkflowError(f"nodes must be > 0, but is {node_value}")
    return f"--nodes={node_value}"


def parse_array_execs(raw_array_execs) -> dict:
    """Parse array exec mapping from executor settings.

    Accepts strict JSON and Python literal dict strings for compatibility with
    shell/CLI forwarding that may rewrite quotes.
    """
    if isinstance(raw_array_execs, dict):
        parsed = raw_array_execs

    elif not isinstance(raw_array_execs, str):
        raise WorkflowError(
            "Invalid value for executor setting `array_execs`: expected str or dict."
        )
    else:
        candidate = raw_array_execs.strip()
        if (
            len(candidate) >= 2
            and candidate[0] == candidate[-1]
            and candidate[0] in ("'", '"')
        ):
            candidate = candidate[1:-1]
        try:
            parsed = json.loads(base64.b64decode(candidate))
        except (json.JSONDecodeError, binascii.Error, ValueError, TypeError):
            try:
                parsed = ast.literal_eval(raw_array_execs)
            except (SyntaxError, ValueError):
                parsed = _parse_compact_array_execs(raw_array_execs)
                if parsed is None:
                    raise WorkflowError(
                        "Failed to parse executor setting `array_execs`. "
                        "Expected JSON, Python dict literal, or compact mapping."
                    ) from None

    if not isinstance(parsed, dict):
        raise WorkflowError(
            "Invalid value for executor setting `array_execs`: expected mapping."
        )

    normalized = {}
    for key, value in parsed.items():
        key_str = str(key).strip()
        if not key_str:
            raise WorkflowError(
                "Invalid value for executor setting `array_execs`: empty task id key."
            )

        if not isinstance(value, str):
            value = str(value)
        value = value.strip()
        if not value or not re.fullmatch(r"[0-9a-fA-F]+", value):
            raise WorkflowError(
                "Invalid value for executor setting `array_execs`: values must be "
                "hex-encoded strings."
            )
        normalized[key_str] = value

    return normalized


def strip_array_execs_option(command: str) -> str:
    """Strip --slurm-jobstep-array-execs and all trailing arguments.

    Truncates the command at the first occurrence of --slurm-jobstep-array-execs
    (in either --flag=value or --flag value form).
    """
    match = re.search(r"\s*--slurm-jobstep-array-execs(?:=|\s)", command)
    if match:
        return command[: match.start()].rstrip()
    return command


def _is_first_array_task(array_index: int) -> bool:
    """Return whether current task is the first job array task.

    Prefers SLURM_ARRAY_TASK_MIN to avoid parsing potentially large array_exec
    mappings in first tasks.
    """
    task_min = os.getenv("SLURM_ARRAY_TASK_MIN")
    if task_min is None:
        return False

    try:
        return array_index == int(task_min)
    except ValueError as err:
        raise WorkflowError(
            f"Invalid SLURM_ARRAY_TASK_MIN value: {task_min!r}."
        ) from err


def _decompress_array_task_call(raw_array_execs: str, array_index: int) -> str:
    """Return decompressed command for one array task index."""
    array_execs = parse_array_execs(raw_array_execs)
    compressed_hex = array_execs.get(str(array_index))
    if compressed_hex is None:
        raise WorkflowError(
            "Missing compressed array command for task index "
            f"{array_index} in executor setting `array_execs`."
        )

    compressed_bytes = bytes.fromhex(compressed_hex)
    return zlib.decompress(compressed_bytes).decode("utf-8")


def _parse_compact_array_execs(raw_array_execs: str) -> dict | None:
    """Parse compact dict-like mapping with bare hex values.

    Expected shape: {2: a0ff..., 3: b19e...}
    """
    text = raw_array_execs.strip()
    if not (text.startswith("{") and text.endswith("}")):
        return None

    inner = text[1:-1]
    if not inner.strip():
        return {}

    pair_pattern = re.compile(r"\s*([0-9]+)\s*:\s*([0-9a-fA-F]+)\s*(?:,|$)")
    parsed: dict[str, str] = {}
    position = 0
    while position < len(inner):
        while position < len(inner) and inner[position].isspace():
            position += 1
        if position >= len(inner):
            break

        match = pair_pattern.match(inner, position)
        if match is None:
            return None

        parsed[match.group(1)] = match.group(2)
        position = match.end()

    return parsed
