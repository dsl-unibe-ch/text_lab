# How to Launch Text Lab

Text Lab runs as an interactive app on the University of Bern's High Performance Computing cluster (UBELIX) via the Open OnDemand portal.


## Step-by-Step Guide

1. Log in to the **[UBELIX Open OnDemand Portal](https://ondemand.hpc.unibe.ch)**.
2. Navigate to **Interactive Apps** or **Data Science Lab Services** and select **Text Lab**.
3. You will see a configuration form.

## Basic Configuration

By default, only the essential options are shown:

| Parameter | Recommended Setting | Description |
| :--- | :--- | :--- |
| **Account** | `gratis` or your available account | Select the account under which the session should run. |
| **Job Time (hours)** | `1` to `4` | Total time you plan to use Text Lab. If the session reaches the selected limit, it will stop automatically. |
| **Email on start** | Checked if the cluster is busy | Sends you an email when your session starts, so you do not have to keep the page open while it waits in the queue. The email goes to the address the cluster has for your account. |
| **Advanced Slurm Options** | Unchecked for most users | Leave unchecked for standard usage. Enable it only if you need to manually choose GPU and other Slurm settings. |

## Advanced Slurm Options

If you check **Advanced Slurm Options**, additional parameters will appear.

| Parameter | Recommended Setting | Description |
| :--- | :--- | :--- |
| **SLURM Partition** | `gpu` | Standard GPU partition for most users. Use `gpu-invest` only if your account and project require it, and `teaching` only for a course, with the `teaching` account and its reservation. |
| **Quality of Service (QoS)** | Depends on your account | Choose a QoS that matches your account and partition. For many standard users, `job_gratis` is the correct choice. |
| **Custom QoS (optional)** | Empty for most users | A QoS that is not in the list, such as your group's investor QoS or `job_interactive` on a paygo account. It replaces the QoS chosen above; choose the partition it belongs to. The command `sqos` lists the QoS you may use. |
| **GPU Type** | `rtx4090` for most tasks | Suitable for most transcription and OCR tasks. Use `A100`, `H100`, or `H200` only if you need more GPU memory or want to run larger LLMs. |
| **Number of GPU(s) requested** | `1` | One GPU is enough for most use cases. Request more than one only for large LLM workloads. |
| **wckey** | Optional | Provide a valid project identifier for accounting if needed. This is usually optional when using the `gratis` account. |
| **Reservation** | Optional | Only fill this in if you have been given an active Slurm reservation name, for example for a workshop or course. |

## Notes on QoS and GPU Selection

- `job_gratis` is typically the default choice for users launching Text Lab with a gratis account.
- `job_gpu` or `job_gpu_preemptable` may be relevant if you are using a specific project allocation.
- `A100` or `H100` are recommended only for larger LLM workloads and usually together with `job_gpu_preemptable`, depending on your account setup.
- If you are unsure, start with the default settings and only enable advanced options when necessary.

## Starting the Session

1. Click **Launch**.
2. Wait for the job to start. The status will change from **Queued** to **Running**. With **Email on start**, you get an email when it does: open **My Interactive Sessions** to find the session.
3. Click **Connect to Text Lab**. Text Lab opens in a new tab, and you are signed in: there is no password to copy.

Each session has its own password, made when the session starts. Only you see it, on your session's card, and **Connect to Text Lab** sends it for you. Without it, nobody else on the cluster can open your session.

You stay signed in until you sign out, close the browser, or the session ends. If Text Lab asks you to sign in (for example in another browser), go back to **My Interactive Sessions** and click **Connect to Text Lab** again.

## Language

Text Lab is available in English, German and French. It follows the language of your browser; to choose another, click the language code (**EN**, **DE** or **FR**) in the bar at the top, or a language below the sign-in form. Text Lab remembers the choice for later sessions. The page is loaded again, so choose the language before you fill in a form or while nothing is being uploaded; jobs that are running are not affected.

The German and French texts were translated by a machine and may contain mistakes; in doubt, the English version applies. So far they cover the navigation, the **Home** page and **Transcription**; the other pages are in English. Progress messages and technical error messages are always in English. The language of the interface does not change your results. If you find a mistake, please write to [support.dsl@unibe.ch](mailto:support.dsl@unibe.ch).

## Before the Session Ends

The bar at the top of Text Lab shows when your session ends and how much time is left. When the session ends, Text Lab stops: jobs still running are cancelled, and all results and files of the session are deleted.

**Download outputs**, next to the time left, saves the files of all your finished jobs at once, as one ZIP with a folder per job. It can be used as soon as a job has finished with files to download. Ten minutes before the end, the button turns red and Text Lab reminds you to download what you want to keep.

## Reporting a Problem

If something goes wrong in Text Lab, the session's log files help us find out what happened. Each session writes them to its own folder in your home directory:

1. In Open OnDemand, open **My Interactive Sessions**.
2. On the card of the session where the problem happened, click the link next to **Session ID**. It opens the session folder in the file browser.
3. Download `output.log`, `textlab.log` and `ollama.log`.
4. Send them to [support.dsl@unibe.ch](mailto:support.dsl@unibe.ch), together with the date and time of the problem and what you were doing. An error message in Text Lab shows an error ID: send it too.

The logs contain technical messages such as errors, file names and model names. An error message can occasionally quote a short piece of the text being processed, so treat the logs as confidentially as your data. They stay in your home directory until you delete the session folder.

## More Information

For more information about Slurm parameters and job configuration on UBELIX, see the **[UBELIX documentation](https://hpc-unibe-ch.github.io/)**.
