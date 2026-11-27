# Setting Up Europe 1 & Europe 2 Repositories (Codespaces & Team Workflow)

This guide covers the setup for creating and maintaining the **Europe 1** (`europe1`) and **Europe 2** (`europe2`) student repositories from the template repository (`olivierjuanedf/ElectricSystemPlanning`):

1. **Creating Repositories from Template (GitHub UI)**
2. **Configuring Team Access in the `olivierjuanedf` Organization**
3. **Teacher-Managed Upstream Synchronization (In-Course Fixes & Updates)**

---

## 1. Create Repositories from Template (GitHub Web UI)

> ⚠️ **Prerequisite**: Ensure that all changes from `main-full` have been propagated to `main` via `python merge_main_full.py` (or `make merge-main-full`) and pushed to GitHub (`git push origin main`) so that students receive a clean template without private teacher materials.

### Step 1.1: Ensure Template Mode is Enabled
1. Open the template repository: **`https://github.com/olivierjuanedf/ElectricSystemPlanning`**.
2. Go to **Settings** $\rightarrow$ **General**.
3. Under the **Repository name** section, verify that **Template repository** is checked:
   - ☑ **Template repository**

### Step 1.2: Create `ElectricSystemPlanning-Europe1`
1. From the repository root page, click the green button **"Use this template"** $\rightarrow$ **"Create a new repository"**.
2. Set the repository options:
   - **Repository template**: `olivierjuanedf/ElectricSystemPlanning`
   - **Owner**: `olivierjuanedf`
   - **Repository name**: `ElectricSystemPlanning-Europe1` (or `ESP-Europe1`)
   - **Description**: `Electric System Planning - Serious Game (Europe 1 Cohort)`
   - **Visibility**: **Private** or **Public** (based on course policy)
   - ⚠️ **Include all branches**: **LEAVE UNCHECKED**.
     > *Leaving this unchecked ensures only the default `main` branch is copied. Private teacher branches (`main-full`) will not be included.*
3. Click **Create repository**.

### Step 1.3: Create `ElectricSystemPlanning-Europe2`
Repeat the exact same steps to create the second Europe:
- **Repository name**: `ElectricSystemPlanning-Europe2` (or `ESP-Europe2`)
- **Description**: `Electric System Planning - Serious Game (Europe 2 Cohort)`
- ⚠️ **Include all branches**: **LEAVE UNCHECKED**.

---

## 2. Organization Team & Access Rights (`olivierjuanedf`)

Instead of managing student invitations on a per-repository basis, create a single GitHub Team in the `olivierjuanedf` organization and grant it development ("Write") access to both Europe repositories.

### Step 2.1: Create the Student Team
1. In the `olivierjuanedf` organization, open the **Teams** page (`https://github.com/orgs/olivierjuanedf/teams`).
2. Click **New team**.
3. Configure the team:
   - **Team name**: e.g., `students` (or `students-2026`)
   - **Team visibility**: **Visible**
4. Click **Create team**.
5. Click **Add a member** and add all student GitHub accounts to this team.

### Step 2.2: Grant Dev Access to Both Repositories
Grant the team **Write** (development) access so students can create country branches, edit JSON files, and run simulations:

1. From the team page (`https://github.com/orgs/olivierjuanedf/teams/students`), select the **Repositories** tab.
2. Click **Add repository**.
3. Add **`ElectricSystemPlanning-Europe1`** and assign the role: **Write**.
4. Add **`ElectricSystemPlanning-Europe2`** and assign the role: **Write**.

---

## 3. Teacher-Managed Upstream Synchronization (In-Course Fixes & Updates)

> 💡 **Scope**: This section is intended for **in-course modifications and bug fixes, once the Europe 1 and Europe 2 repositories have already been created and are actively used by students**. Use this procedure whenever you need to hotfix a bug, adjust parameters, or update ERAA data mid-session without disrupting students' workspaces.

When you create a repository with **"Use this template"**, GitHub creates an independent initial commit. This means the template and student repositories have **unrelated Git histories**.

To spare students from encountering Git errors like `fatal: refusing to merge unrelated histories`, **the teacher performs the upstream merge into `Europe1` and `Europe2`**. The students do not have to make any Git commits or manage remotes.


### Step 3.1: Teacher Prepares the Fix on the Template
In your local clone of the template repository:
```bash
# 1. Apply fix to main-full and commit
git checkout main-full
# ... make your fix ...
git commit -am "fix: update parameter X"

# 2. Propagate to main via the automated merge script
python merge_main_full.py -m "Merge upstream fix: update parameter X"

# 3. Push to template origin
git push origin main
```

---

### Step 3.2: Teacher Pushes Updates into `Europe1` and `Europe2`
Configure the remotes for `Europe1` and `Europe2` on your machine (one-time setup):
```bash
git remote add europe1 https://github.com/olivierjuanedf/ElectricSystemPlanning-Europe1.git
git remote add europe2 https://github.com/olivierjuanedf/ElectricSystemPlanning-Europe2.git
```

Directly force-push the updated `main` branch to both student repositories:
```bash
git checkout main
git push --force europe1 main:main
git push --force europe2 main:main
```
*(This cleanly aligns both student repositories with the latest template commits and avoids any history merge complications).*

---

### Step 3.3: Students Recreate their Codespace (Fresh Start)

Students do **not** need to run any Git commands (they save their outputs outside git)

1. On their repository page (`ElectricSystemPlanning-Europe1` or `Europe2`), click the green **Code** button $\rightarrow$ **Codespaces** tab (or go to `https://github.com/codespaces`).
2. Click the three dots (`...`) next to their active Codespace $\rightarrow$ select **Delete**.
3. Click **Create codespace on main**.

A fresh Codespace is launched with the latest code and fixes applied, ready to use immediately.
